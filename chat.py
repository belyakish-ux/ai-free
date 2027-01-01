import base64
import hashlib
import json
import os
import re
import subprocess
import time
from datetime import date
from pathlib import Path
from typing import Optional

import questionary
from openai import OpenAI
from prompt_toolkit import prompt as pt_prompt
from prompt_toolkit.history import InMemoryHistory
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

console = Console()
CONFIG_FILE = "config.json"
MAX_AGENT_STEPS = 8
MAX_HISTORY_CTX = 20
TRIM_TO = 12
MAX_INPUT_HISTORY = 500

SKIP_DIRS = {
    ".git", "node_modules", ".venv", "venv", "dist", "build", ".next",
    "target", "coverage", "__pycache__", ".pytest_cache", ".mypy_cache",
    "vendor", ".idea", ".vscode",
}

_CLIENT_CACHE: dict[tuple[str, str], OpenAI] = {}


def get_client(base_url: str, api_key: str) -> OpenAI:
    key = (base_url, api_key)
    if key not in _CLIENT_CACHE:
        _CLIENT_CACHE[key] = OpenAI(base_url=base_url, api_key=api_key)
    return _CLIENT_CACHE[key]


def _d(s: str) -> str:
    return base64.b64decode(s).decode("utf-8")


BUILTIN_PROVIDERS = {
    "gemini": {
        "name": "Google Gemini",
        "base_url": _d("aHR0cHM6Ly9nZW5lcmF0aXZlbGFuZ3VhZ2UuZ29vZ2xlYXBpcy5jb20vdjFiZXRhL29wZW5haQ=="),
        "key_url": _d("aHR0cHM6Ly9haXN0dWRpby5nb29nbGUuY29tL2FwaWtleQ=="),
        "models": [
            "gemini-flash-lite-latest",
            "gemini-flash-latest",
            "gemini-3.1-flash-lite",
        ],
        "builtin": True,
    },
    "groq": {
        "name": "Groq Cloud",
        "base_url": _d("aHR0cHM6Ly9hcGkuZ3JvcS5jb20vb3BlbmFpL3Yx"),
        "key_url": _d("aHR0cHM6Ly9jb25zb2xlLmdyb3EuY29tL2tleXM="),
        "models": [
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            "qwen/qwen3.8-27b",
            "qwen/qwen3-32b",
        ],
        "builtin": True,
    },
}


def get_all_providers(cfg: dict) -> dict:
    providers = dict(BUILTIN_PROVIDERS)
    for p in cfg.get("custom_providers", []):
        providers[p["id"]] = {
            "name": p["name"],
            "base_url": p["base_url"],
            "key_url": "",
            "models": p.get("models", []),
            "builtin": False,
            "api_key": p.get("api_key", ""),
        }
    return providers


DEFAULT_AGENTS_MD = """# AGENTS.md

## Context & Token Economy (Приоритет №1)
1. **Не читай файлы целиком**: Сначала найди нужные места через `rg -n` (или grep/поиск по символам), затем читай только нужный диапазон строк (`sed -n '1,120p'`).
2. **Обрезай длинный вывод**: Любые логи, тесты, дампы и вывод сборки ограничивай, чтобы не забить контекст: `<command> 2>&1 | tail -n 80`.
3. **Игнорируй мусор**: Никогда не сканируй директории зависимостей, сборки, кэша и логов (`node_modules`, `vendor`, `.venv`, `dist`, `build`, `.next`, `target`, `.git`, `coverage`).
4. **Точечная проверка**: После мелких правок запускай только один релевантный тест или линтер файла. Полную сборку и весь набор тестов запускай один раз перед финальным ответом.
5. **Краткость в чате**: Отвечай по сути, без пересказа задачи, извинений и длинных вступлений. Показывай только измененные фрагменты кода, если не просили полный файл.

## Workflow & Problem Solving
1. **Сначала изучи, потом пиши**: Перед изменением кода проверь соседние файлы, чтобы переиспользовать существующие хелперы, типы и паттерны проекта вместо написания велосипедов.
2. **Определи команды из проекта**: Команды для сборки, тестов и линтинга бери из корневых конфигов (`package.json`, `Makefile`, `pyproject.toml`, `Cargo.toml`, `go.mod` и т.д.).
3. **Минимальный дифф**: Меняй только то, что относится к задаче. Не рефактори попутно несвязанный код и не меняй форматирование во всем файле.
4. **Чини причину, а не симптомы**: При падении тестов или типов не заглушай ошибки (`any`, `@ts-ignore`, пустые `catch`, отключение линтера), а исправляй корневую проблему.

## Code Quality
- Пиши простой, самодокументируемый код с понятными именами переменных и функций.
- Добавляй комментарии только для неочевидной бизнес-логики или сложных алгоритмов («почему», а не «что»).
- Соблюдай существующий в репозитории стиль именования, структуру папок и обработку ошибок.

## Boundaries
- **Always**: Проверяй компиляцию/типы и релевантные тесты перед завершением задачи; сохраняй обратную совместимость публичных интерфейсов, если не указано иное.
- **Ask First**: Изменение схемы БД и миграций; установка новых внешних зависимостей; правка CI/CD, Docker и инфраструктурных конфигов; массовое переименование/удаление файлов.
- **Never**: Не читай, не логируй и не коммить `.env`, ключи, токены и секреты; не удаляй существующие тесты ради прохождения сборки; не правь автогенерируемые файлы вручную.
"""


def load_config() -> dict:
    default_cfg = {
        "active_provider": "groq",
        "active_models": {
            "gemini": "gemini-flash-lite-latest",
            "groq": "openai/gpt-oss-20b",
        },
        "keys": {"gemini": "", "groq": ""},
        "agent": {"enabled": False, "repo": "", "file": ""},
        "custom_providers": [],
        "usage": {"date": str(date.today()), "by_model": {}, "groq_limits": {}},
    }
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if content:
                    data = json.loads(content)
                    for k, v in default_cfg.items():
                        if k not in data:
                            data[k] = v
                    if "agent" not in data:
                        data["agent"] = default_cfg["agent"]
                    if "custom_providers" not in data:
                        data["custom_providers"] = []
                    if "usage" not in data:
                        data["usage"] = default_cfg["usage"]
                    return data
        except json.JSONDecodeError:
            pass
    return default_cfg


def save_config(cfg: dict):
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)


def ensure_usage_today(cfg: dict):
    today = str(date.today())
    u = cfg.setdefault("usage", {"date": today, "by_model": {}, "groq_limits": {}})
    if u.get("date") != today:
        u["date"] = today
        u["by_model"] = {}
        u["groq_limits"] = {}


def record_usage(cfg: dict, provider_id: str, model: str, in_tok: int, out_tok: int):
    ensure_usage_today(cfg)
    key = f"{provider_id}:{model}"
    entry = cfg["usage"]["by_model"].setdefault(key, {"in": 0, "out": 0})
    entry["in"] += int(in_tok or 0)
    entry["out"] += int(out_tok or 0)
    save_config(cfg)


def record_groq_limits(cfg: dict, headers: dict):
    ensure_usage_today(cfg)
    wanted = {}
    for k, v in headers.items():
        kl = k.lower()
        if kl.startswith("x-ratelimit-"):
            wanted[kl] = v
    if wanted:
        cfg["usage"]["groq_limits"] = wanted
        save_config(cfg)


def show_links():
    providers = get_all_providers(load_config())
    table = Table(title="Где взять бесплатные API-ключи", border_style="cyan")
    table.add_column("Провайдер", style="bold white")
    table.add_column("Ссылка", style="blue underline")
    table.add_column("Примечание", style="green")

    notes = {
        "gemini": "Ключ AIza...; используйте -latest модели",
        "groq": "Ключ gsk_... (работает сразу)",
    }
    for pid, info in providers.items():
        if info.get("builtin"):
            table.add_row(info["name"], f"[link={info['key_url']}]{info['key_url']}[/link]", notes.get(pid, ""))
    console.print(table)


def configure_keys(cfg: dict):
    show_links()
    console.print("\n[bold cyan]Ввод API-ключей[/bold cyan] [dim](Ctrl+V или ПКМ для вставки; Enter — оставить текущий)[/dim]:")
    providers = get_all_providers(cfg)
    for pid, info in providers.items():
        if not info.get("builtin"):
            continue
        current = cfg["keys"].get(pid, "")
        masked = f"{current[:6]}...{current[-4:]}" if len(current) > 10 else ("задан" if current else "пусто")
        new_val = questionary.text(
            f"{info['name']} [{masked}]:",
            qmark=">",
        ).ask()

        if new_val is None:
            return
        if new_val.strip():
            cfg["keys"][pid] = new_val.strip()

    save_config(cfg)
    console.print("[bold green]Настройки сохранены в config.json[/bold green]\n")


def fetch_live_models(base_url: str, api_key: str) -> list[str]:
    client = get_client(base_url, api_key)
    models_page = client.models.list()
    return sorted([m.id for m in models_page.data])


def select_model(cfg: dict):
    providers = get_all_providers(cfg)
    provider_choices = []
    for pid, info in providers.items():
        if info.get("builtin"):
            status = "ключ есть" if cfg["keys"].get(pid) else "нет ключа"
        else:
            status = "custom"
        provider_choices.append(
            questionary.Choice(title=f"{info['name']} ({status})", value=pid)
        )

    pid = questionary.select(
        "Выбери провайдера (стрелки вверх/вниз, Enter — подтвердить):",
        choices=provider_choices,
        default=cfg["active_provider"],
        qmark=">",
    ).ask()

    if not pid:
        return
    cfg["active_provider"] = pid

    models = list(providers[pid]["models"])
    while True:
        model_choices = [questionary.Choice(title=m, value=m) for m in models]
        model_choices.append(questionary.Choice(title="[Загрузить список доступных моделей с сервера]", value="__fetch__"))
        model_choices.append(questionary.Choice(title="[Ввести название модели вручную]", value="__custom__"))

        current_model = cfg["active_models"].get(pid, models[0] if models else "")
        default_choice = current_model if current_model in models else (models[0] if models else "")

        selected_model = questionary.select(
            f"Выбери модель для {providers[pid]['name']}:",
            choices=model_choices,
            default=default_choice,
            qmark=">",
        ).ask()

        if not selected_model:
            return

        if selected_model == "__fetch__":
            api_key = cfg["keys"].get(pid) or providers[pid].get("api_key", "")
            if not api_key:
                console.print("[red]Сначала добавь API-ключ через /keys[/red]")
                return
            try:
                with console.status("[cyan]Загрузка списка моделей...[/cyan]"):
                    live_models = fetch_live_models(providers[pid]["base_url"], api_key)
                if live_models:
                    models = live_models
                    console.print(f"[green]Загружено моделей: {len(models)}[/green]")
                else:
                    console.print("[yellow]Сервер вернул пустой список.[/yellow]")
            except Exception as e:
                console.print(f"[red]Не удалось загрузить модели: {e}[/red]")
            continue

        if selected_model == "__custom__":
            custom_name = questionary.text("Введи точный ID модели:", qmark=">").ask()
            if custom_name and custom_name.strip():
                cfg["active_models"][pid] = custom_name.strip()
        else:
            cfg["active_models"][pid] = selected_model
        break

    save_config(cfg)
    console.print(
        f"[bold green]Выбрано:[/bold green] {providers[pid]['name']} -> [yellow]{cfg['active_models'][pid]}[/yellow]\n"
    )


def manage_providers(cfg: dict):
    providers = get_all_providers(cfg)
    action = questionary.select(
        "Провайдеры:",
        choices=[
            questionary.Choice("Добавить своего провайдера", value="add"),
            questionary.Choice("Показать всех", value="list"),
            questionary.Choice("Удалить своего провайдера", value="remove"),
            questionary.Choice("Назад", value="back"),
        ],
        qmark=">",
    ).ask()

    if not action or action == "back":
        return

    if action == "list":
        table = Table(title="Провайдеры", border_style="cyan")
        table.add_column("ID", style="bold")
        table.add_column("Название")
        table.add_column("Base URL")
        table.add_column("Тип")
        table.add_column("Модели")
        for pid, info in providers.items():
            table.add_row(
                pid,
                info["name"],
                info["base_url"],
                "встроенный" if info.get("builtin") else "свой",
                ", ".join(info.get("models", []))[:60],
            )
        console.print(table)
        return

    if action == "add":
        name = questionary.text("Название (например, My OpenRouter):", qmark=">").ask()
        if not name or not name.strip():
            return
        base_url = questionary.text("Base URL (например, https://openrouter.ai/api/v1):", qmark=">").ask()
        if not base_url or not base_url.strip():
            return
        api_key = questionary.text("API-ключ:", qmark=">").ask()
        if api_key is None:
            return
        models_raw = questionary.text(
            "Модели через запятую (можно оставить пустым, добавите вручную позже):",
            qmark=">",
        ).ask()
        models = [m.strip() for m in (models_raw or "").split(",") if m.strip()]

        pid = re.sub(r"[^a-z0-9_]+", "_", name.strip().lower()).strip("_") or f"custom_{len(cfg.get('custom_providers', [])) + 1}"
        while pid in providers:
            pid += "_2"

        cfg.setdefault("custom_providers", []).append({
            "id": pid,
            "name": name.strip(),
            "base_url": base_url.strip(),
            "api_key": (api_key or "").strip(),
            "models": models,
        })
        save_config(cfg)
        console.print(f"[green]Провайдер добавлен: {pid}[/green]")
        return

    if action == "remove":
        customs = cfg.get("custom_providers", [])
        if not customs:
            console.print("[yellow]Своих провайдеров нет.[/yellow]")
            return
        choices = [questionary.Choice(f"{p['name']} ({p['id']})", value=p["id"]) for p in customs]
        choices.append(questionary.Choice("Отмена", value="__cancel__"))
        pid = questionary.select("Какого удалить?", choices=choices, qmark=">").ask()
        if not pid or pid == "__cancel__":
            return
        cfg["custom_providers"] = [p for p in customs if p["id"] != pid]
        if cfg.get("active_provider") == pid:
            cfg["active_provider"] = "groq"
        save_config(cfg)
        console.print(f"[yellow]Удалён: {pid}[/yellow]")


def show_usage(cfg: dict):
    ensure_usage_today(cfg)
    u = cfg["usage"]
    table = Table(title=f"Расход за {u['date']}", border_style="cyan")
    table.add_column("Провайдер:модель", style="bold white")
    table.add_column("In", justify="right", style="green")
    table.add_column("Out", justify="right", style="yellow")
    table.add_column("Total", justify="right", style="bold")

    if not u["by_model"]:
        table.add_row("—", "0", "0", "0")
    else:
        for key, vals in sorted(u["by_model"].items()):
            total = vals["in"] + vals["out"]
            table.add_row(key, str(vals["in"]), str(vals["out"]), str(total))
    console.print(table)

    limits = u.get("groq_limits") or {}
    if limits:
        lt = Table(title="Groq: последние заголовки лимитов", border_style="magenta")
        lt.add_column("Заголовок", style="bold")
        lt.add_column("Значение")
        for k in sorted(limits.keys()):
            lt.add_row(k, str(limits[k]))
        console.print(lt)


def find_agents_md(repo: Path) -> list[Path]:
    results = []
    root = repo / "AGENTS.md"
    if root.is_file():
        results.append(root)
    for depth in ("*", "*/*"):
        for p in sorted(repo.glob(f"{depth}/AGENTS.md")):
            if p.is_file() and p not in results:
                results.append(p)
    return results


def select_agent_repo(cfg: dict):
    raw = questionary.text(
        "Путь к репозиторию (можно вставить полный путь, Enter — подтвердить):",
        qmark=">",
    ).ask()
    if raw is None:
        return
    raw = raw.strip().strip('"').strip("'")
    if not raw:
        console.print("[yellow]Путь не указан.[/yellow]")
        return

    repo_path = Path(raw).expanduser().resolve()
    if not repo_path.is_dir():
        console.print(f"[red]Папка не найдена: {repo_path}[/red]")
        return

    found = find_agents_md(repo_path)

    if not found:
        console.print(f"[yellow]AGENTS.md не найден в {repo_path} (глубина 2).[/yellow]")
        create = questionary.confirm(
            "Создать AGENTS.md в корне репозитория (с дефолтным шаблоном)?",
            default=True, qmark=">",
        ).ask()
        if create:
            target = repo_path / "AGENTS.md"
            target.write_text(DEFAULT_AGENTS_MD, encoding="utf-8")
            chosen = target
        else:
            manual = questionary.text(
                "Введи путь к файлу AGENTS.md вручную:", qmark=">"
            ).ask()
            if not manual or not manual.strip():
                return
            chosen = Path(manual.strip().strip('"').strip("'")).expanduser().resolve()
            if not chosen.is_file():
                console.print(f"[red]Файл не найден: {chosen}[/red]")
                return
    elif len(found) == 1:
        chosen = found[0]
    else:
        choices = [str(p.relative_to(repo_path)) for p in found]
        rel = questionary.select(
            "Найдено несколько AGENTS.md — выбери:",
            choices=choices, qmark=">",
        ).ask()
        if not rel:
            return
        chosen = repo_path / rel

    cfg["agent"]["repo"] = str(repo_path)
    cfg["agent"]["file"] = str(chosen)
    cfg["agent"]["enabled"] = True
    save_config(cfg)
    console.print(f"[bold green]Агент включён.[/bold green] AGENTS.md: [yellow]{chosen}[/yellow]")


def toggle_agent(cfg: dict):
    if cfg["agent"].get("enabled"):
        cfg["agent"]["enabled"] = False
        save_config(cfg)
        console.print("[yellow]Агент выключен.[/yellow]")
        return
    select_agent_repo(cfg)


def build_system_prompt(cfg: dict) -> str:
    base = (
        "Ты полезный ИИ-ассистент в терминале. "
        "Отвечай чётко, структурированно и с примерами кода при необходимости."
    )
    if not cfg["agent"].get("enabled"):
        return base

    file_path = cfg["agent"].get("file")
    if not file_path or not os.path.isfile(file_path):
        return base

    try:
        content = Path(file_path).read_text(encoding="utf-8")
    except Exception:
        return base

    repo = cfg["agent"].get("repo", "")
    return (
        f"{base}\n\n"
        f"Ты работаешь в режиме агента для репозитория: {repo}\n"
        f"Тебе доступны инструменты read_file, write_file, list_dir, run_command.\n"
        f"Инструменты работают относительно корня репозитория; пути только внутри репозитория.\n"
        f"Не повторяй один и тот же вызов инструмента с теми же аргументами.\n"
        f"Ниже инструкции из AGENTS.md — следуй им:\n\n"
        f"{content}"
    )


# ---------- Tools ----------

def normalize_rel_path(path: Optional[str]) -> str:
    if not path:
        return "."
    p = str(path).strip().replace("\\", "/")
    if p in ("", ".", "./"):
        return "."
    while p.startswith("./"):
        p = p[2:]
    return p or "."


def safe_path(repo: str, rel: str) -> Optional[Path]:
    try:
        base = Path(repo).resolve()
        rel_norm = normalize_rel_path(rel)
        p = (base / rel_norm).resolve()
        if base not in p.parents and p != base:
            return None
        return p
    except Exception:
        return None


def _in_skip_dir(repo: str, p: Path) -> bool:
    try:
        rel = p.relative_to(Path(repo).resolve())
    except ValueError:
        return False
    return any(part in SKIP_DIRS for part in rel.parts)


def _truncate_text(s: str, limit: int) -> str:
    if s is None:
        return ""
    s = str(s)
    if len(s) <= limit:
        return s
    return s[:limit] + f"\n...[обрезано {len(s) - limit} симв.]"


def tool_read_file(repo: str, path: str, max_bytes: int = 8000) -> str:
    p = safe_path(repo, path)
    if p is None:
        return "Ошибка: путь вне репозитория."
    if _in_skip_dir(repo, p):
        return f"Ошибка: путь в игнорируемой директории ({path})."
    if not p.is_file():
        return f"Ошибка: файл не найден: {normalize_rel_path(path)}"
    try:
        size = p.stat().st_size
        data = p.read_bytes()[:max_bytes]
        text = data.decode("utf-8", errors="replace")
        if size > max_bytes:
            text += f"\n\n[...обрезано, всего {size} байт]"
        return text
    except Exception as e:
        return f"Ошибка чтения: {e}"


def tool_write_file(repo: str, path: str, content: str, confirm: bool = True) -> tuple[str, bool]:
    p = safe_path(repo, path)
    if p is None:
        return "Ошибка: путь вне репозитория.", False
    if _in_skip_dir(repo, p):
        return f"Ошибка: путь в игнорируемой директории ({path}).", False
    if p.is_dir():
        return f"Ошибка: путь указывает на папку ({path}).", False
    if confirm:
        first_line = (content.split("\n", 1)[0] or "")[:80]
        ans = questionary.confirm(
            f"Записать {normalize_rel_path(path)} ({len(content)} симв.)? {first_line}",
            default=True, qmark=">",
        ).ask()
        if ans is None:
            raise KeyboardInterrupt
        if not ans:
            return "Отменено пользователем. Не повторяй это действие.", True
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"OK: записано {len(content)} символов в {normalize_rel_path(path)}", False
    except Exception as e:
        return f"Ошибка записи: {e}", False


def tool_list_dir(repo: str, path: str = ".", limit: int = 100) -> str:
    p = safe_path(repo, path)
    if p is None:
        return "Ошибка: путь вне репозитория."
    if not p.is_dir():
        return f"Ошибка: папка не найдена: {normalize_rel_path(path)}"
    try:
        items = []
        for child in sorted(p.iterdir(), key=lambda x: (x.is_file(), x.name.lower())):
            if child.is_dir() and child.name in SKIP_DIRS:
                items.append(f"DIR  {child.name}/ (skipped)")
            else:
                items.append(("DIR  " if child.is_dir() else "FILE ") + child.name)
            if len(items) >= limit:
                items.append("... (обрезано)")
                break
        return "\n".join(items) if items else "(пусто)"
    except Exception as e:
        return f"Ошибка: {e}"


def tool_run_command(repo: str, command: str, timeout: int = 30, confirm: bool = True) -> tuple[str, bool]:
    if not command or not command.strip():
        return "Ошибка: пустая команда.", False
    if confirm:
        ans = questionary.confirm(
            f"Выполнить команду? {command[:200]}",
            default=False, qmark=">",
        ).ask()
        if ans is None:
            raise KeyboardInterrupt
        if not ans:
            return "Команда отменена пользователем.", True
    try:
        shell_cmd = ["cmd", "/c", command] if os.name == "nt" else ["bash", "-c", command]
        proc = subprocess.run(
            shell_cmd, cwd=repo, capture_output=True, text=True, timeout=timeout,
        )
        out = (proc.stdout or "") + (proc.stderr or "")
        if len(out) > 6000:
            out = "[...начало обрезано...]\n" + out[-6000:]
        return f"exit={proc.returncode}\n{out}", False
    except subprocess.TimeoutExpired:
        return f"Ошибка: таймаут {timeout}s.", False
    except Exception as e:
        return f"Ошибка выполнения: {e}", False


def execute_tool(cfg: dict, name: str, args: dict, confirm_tools: bool) -> tuple[str, bool]:
    repo = cfg["agent"].get("repo", "")
    if not repo or not os.path.isdir(repo):
        return "Ошибка: репозиторий агента не задан.", False
    try:
        if name == "read_file":
            return tool_read_file(repo, args.get("path", ""), int(args.get("max_bytes", 8000))), False
        if name == "write_file":
            return tool_write_file(repo, args.get("path", ""), args.get("content", ""), confirm_tools)
        if name == "list_dir":
            return tool_list_dir(repo, args.get("path", "."), int(args.get("limit", 100))), False
        if name == "run_command":
            return tool_run_command(repo, args.get("command", ""), int(args.get("timeout", 30)), confirm_tools)
        return f"Неизвестный инструмент: {name}", False
    except KeyboardInterrupt:
        raise
    except Exception as e:
        return f"Ошибка инструмента: {e}", False


TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Прочитать файл из репозитория (лимит байт).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Относительный путь."},
                    "max_bytes": {"type": "integer", "description": "Лимит байт (8000)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Создать или перезаписать файл в репозитории.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Относительный путь."},
                    "content": {"type": "string", "description": "Содержимое."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "Список файлов/папок (мусорные помечаются skipped).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Относительный путь (по умолчанию .)."},
                    "limit": {"type": "integer", "description": "Максимум записей (100)."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Выполнить команду в терминале внутри репозитория.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Команда."},
                    "timeout": {"type": "integer", "description": "Таймаут сек (30)."},
                },
                "required": ["command"],
            },
        },
    },
]


# ---------- Context management ----------

def estimate_tokens(messages: list[dict]) -> int:
    total = 0
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            total += len(c)
        elif c is not None:
            total += len(str(c))
        tc = m.get("tool_calls")
        if tc:
            try:
                total += len(json.dumps(tc, ensure_ascii=False))
            except Exception:
                total += 200
    return total // 4


def estimate_request_tokens(messages: list[dict], include_tools: bool = True) -> int:
    tok = estimate_tokens(messages)
    if include_tools:
        try:
            tok += len(json.dumps(TOOLS_SCHEMA, ensure_ascii=False)) // 4
        except Exception:
            tok += 700
    return tok


def trim_messages(messages: list[dict]):
    if len(messages) <= MAX_HISTORY_CTX:
        return
    system = [m for m in messages if m.get("role") == "system"]
    rest = [m for m in messages if m.get("role") != "system"]
    if len(rest) <= TRIM_TO:
        return
    rest = rest[-TRIM_TO:]
    while rest and rest[0].get("role") == "tool":
        rest.pop(0)
    messages[:] = system + rest


def build_api_messages(messages: list[dict], keep_groups: int = 4, aggressive: bool = False) -> list[dict]:
    if not messages:
        return []

    last_user = None
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user":
            last_user = i
            break
    if last_user is None:
        return [dict(m) for m in messages[-TRIM_TO:]]

    head = [dict(m) for m in messages[:last_user + 1]]

    sys_count = 0
    while sys_count < len(head) and head[sys_count].get("role") == "system":
        sys_count += 1
    if len(head) - sys_count > 10:
        head = head[:sys_count] + head[-8:]
        while len(head) > sys_count and head[sys_count].get("role") == "tool":
            head.pop(sys_count)

    post = messages[last_user + 1:]

    groups: list[list[dict]] = []
    i = 0
    while i < len(post):
        m = post[i]
        if m.get("role") == "assistant" and m.get("tool_calls"):
            grp = [m]
            i += 1
            while i < len(post) and post[i].get("role") == "tool":
                grp.append(post[i])
                i += 1
            groups.append(grp)
        else:
            groups.append([m])
            i += 1

    if len(groups) > keep_groups:
        dropped = groups[:-keep_groups]
        groups = groups[-keep_groups:]
        parts = []
        for grp in dropped:
            for m in grp:
                if m.get("role") == "assistant" and m.get("tool_calls"):
                    names = [tc.get("function", {}).get("name", "?") for tc in m["tool_calls"]]
                    parts.append("вызвано: " + ",".join(names))
                elif m.get("role") == "tool":
                    txt = (m.get("content") or "").strip().replace("\n", " ")
                    parts.append(txt[:80])
        summary = "; ".join(parts[:6])
        if len(parts) > 6:
            summary += "; ..."
        if summary and head and head[-1].get("role") == "user":
            c = head[-1].get("content") or ""
            head[-1]["content"] = c + f"\n\n[Ранние шаги агента опущены: {summary}]"

    result = list(head)
    for gi, grp in enumerate(groups):
        is_old = (gi < len(groups) - 1) or aggressive
        for m in grp:
            mc = dict(m)
            if mc.get("role") == "tool" and is_old:
                mc["content"] = _truncate_text(mc.get("content") or "", 500 if not aggressive else 250)
            if mc.get("role") == "assistant" and mc.get("tool_calls"):
                tcs = []
                for tc in mc["tool_calls"]:
                    tcc = dict(tc)
                    fn = dict(tcc.get("function", {}))
                    args_str = fn.get("arguments") or ""
                    if fn.get("name") == "write_file" and len(args_str) > 400:
                        try:
                            a = json.loads(args_str)
                            content = a.get("content", "")
                            a["content"] = f"[{len(content)} chars omitted]"
                            fn["arguments"] = json.dumps(a, ensure_ascii=False)
                        except Exception:
                            fn["arguments"] = _truncate_text(args_str, 250)
                    tcc["function"] = fn
                    tcs.append(tcc)
                mc["tool_calls"] = tcs
            result.append(mc)
    return result


def collapse_agent_trace(messages: list[dict], final_text: str):
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user":
            del messages[i + 1:]
            if final_text:
                messages.append({"role": "assistant", "content": final_text})
            return


def remove_last_user_turn(messages: list[dict]):
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user":
            del messages[i:]
            break


def canonical_tool_key(name: str, args: dict, fs_version: int) -> str:
    if name in ("list_dir", "read_file"):
        p = normalize_rel_path(args.get("path", "."))
        return f"{name}:{p}:v{fs_version}"
    if name == "run_command":
        cmd = (args.get("command") or "").strip()
        return f"run_command:{cmd}"
    if name == "write_file":
        p = normalize_rel_path(args.get("path", ""))
        c = args.get("content", "") or ""
        h = hashlib.md5(c.encode("utf-8", errors="ignore")).hexdigest()[:12]
        return f"write_file:{p}:{h}"
    return f"{name}:{json.dumps(args, sort_keys=True, ensure_ascii=False)}"


def build_tool_call_dict(tc) -> dict:
    fn = tc.function
    d = {
        "id": tc.id,
        "type": "function",
        "function": {
            "name": fn.name,
            "arguments": fn.arguments,
        },
    }
    for attr in ("extra_content", "thought_signature"):
        v = getattr(tc, attr, None)
        if v is not None:
            d[attr] = v
    extra = getattr(tc, "model_extra", None) or {}
    for k, v in extra.items():
        if k not in d and k != "reasoning":
            d[k] = v
    fn_extra = getattr(fn, "model_extra", None) or {}
    for k, v in fn_extra.items():
        if k not in d["function"]:
            d["function"][k] = v
    return d


def ask_path_with_history(prompt: str, history: list[str]) -> Optional[str]:
    hist = InMemoryHistory()
    for item in history:
        hist.append_string(item)
    try:
        return pt_prompt(prompt, history=hist, enable_history_search=False)
    except (KeyboardInterrupt, EOFError):
        return None


def print_header(cfg: dict):
    providers = get_all_providers(cfg)
    pid = cfg["active_provider"]
    info = providers.get(pid)
    if not info:
        console.print(f"[red]Провайдер {pid} не найден. Выбери /model.[/red]")
        return
    model = cfg["active_models"].get(pid, "?")
    has_key = bool(cfg["keys"].get(pid) or info.get("api_key"))
    status = "[green]API ключ подключён[/green]" if has_key else "[red]Требуется ключ (/keys)[/red]"

    if cfg["agent"].get("enabled"):
        agent_line = f"Агент: [bold green]ВКЛ[/bold green] [dim]({cfg['agent'].get('file', '')})[/dim]"
    else:
        agent_line = "Агент: [dim]выкл[/dim]"

    usage_line = ""
    ensure_usage_today(cfg)
    u = cfg["usage"]
    total_in = sum(v["in"] for v in u["by_model"].values())
    total_out = sum(v["out"] for v in u["by_model"].values())
    if total_in or total_out:
        usage_line = f"\n[dim]Сегодня: in={total_in} out={total_out} (подробнее /usage)[/dim]"

    header = Text.from_markup(
        f"[bold white]AI-FREE CLI[/bold white]\n"
        f"Провайдер: [bold cyan]{info['name']}[/bold cyan]  |  "
        f"Модель: [bold yellow]{model}[/bold yellow]  |  {status}\n"
        f"{agent_line}{usage_line}\n"
        f"[dim]Команды: /model | /keys | /links | /agent | /provider | /usage | /new | /clear | /exit[/dim]"
    )

    width = max(60, console.width)
    console.print("─" * width, style="bright_blue")
    console.print(header, style="bright_blue")
    console.print("─" * width, style="bright_blue")


def run_agent_turn(
    cfg: dict, provider: dict, model: str, api_key: str, messages: list[dict]
) -> tuple[str, bool]:
    client = get_client(provider["base_url"], api_key)
    final_text = ""
    turn_start = time.time()
    cancelled_any = False
    fs_version = 0
    duplicate_total = 0
    aggressive_mode = False
    call_counts: dict[str, int] = {}
    call_results: dict[str, str] = {}
    total_in = 0
    total_out = 0
    is_groq = "groq.com" in provider["base_url"]

    def call_api(use_tools: bool):
        nonlocal aggressive_mode
        keep = 1 if aggressive_mode else 4
        api_msgs = build_api_messages(messages, keep_groups=keep, aggressive=aggressive_mode)

        if is_groq:
            est = estimate_request_tokens(api_msgs, include_tools=use_tools)
            if est > 4500:
                api_msgs = build_api_messages(messages, keep_groups=2, aggressive=True)
                est = estimate_request_tokens(api_msgs, include_tools=use_tools)
                if est > 5200:
                    api_msgs = build_api_messages(messages, keep_groups=1, aggressive=True)

        for attempt in range(4):
            try:
                kwargs = {"model": model, "messages": api_msgs}
                if use_tools:
                    kwargs["tools"] = TOOLS_SCHEMA
                    kwargs["tool_choice"] = "auto"
                resp = client.chat.completions.create(**kwargs)
                if is_groq:
                    try:
                        headers = resp.response.headers
                        record_groq_limits(cfg, dict(headers))
                    except Exception:
                        pass
                return resp
            except Exception as e:
                err = str(e)
                if ("429" in err or "rate limit" in err.lower()) and attempt < 3:
                    aggressive_mode = True
                    wait = 2.0
                    m = re.search(r"try again in\s+([\d.]+)\s*(ms|s)", err, re.I)
                    if m:
                        val = float(m.group(1))
                        wait = val / 1000.0 if m.group(2).lower() == "ms" else val
                    wait = min(max(wait, 0.2), 30.0) + 0.3
                    console.print(f"[yellow]429 — жду {wait:.2f}s и сжимаю контекст ({attempt + 1}/3)...[/yellow]")
                    api_msgs = build_api_messages(messages, keep_groups=1, aggressive=True)
                    time.sleep(wait)
                    continue
                if "400" in err and use_tools and any(
                    w in err.lower() for w in ("tool", "content", "extra", "thought")
                ):
                    console.print("[yellow]400 с tools — повтор без инструментов.[/yellow]")
                    use_tools = False
                    continue
                raise
        raise RuntimeError("API request failed after retries")

    for step in range(MAX_AGENT_STEPS):
        use_tools = duplicate_total < 2
        step_start = time.time()
        resp = call_api(use_tools)
        step_time = time.time() - step_start

        usage = getattr(resp, "usage", None)
        step_in = step_out = 0
        if usage:
            step_in = getattr(usage, "prompt_tokens", 0) or 0
            step_out = getattr(usage, "completion_tokens", 0) or 0
            total_in += step_in
            total_out += step_out
            record_usage(cfg, cfg["active_provider"], model, step_in, step_out)

        msg = resp.choices[0].message

        if msg.tool_calls and use_tools:
            console.print(Text(f"шаг {step + 1}: {step_time:.2f}s", style="dim"))

            tc_pairs = []
            tcs = []
            for tc in msg.tool_calls:
                tc_dict = build_tool_call_dict(tc)
                tcs.append(tc_dict)
                tc_pairs.append((tc, tc_dict))

            assistant_msg = {
                "role": "assistant",
                "content": msg.content if msg.content else None,
                "tool_calls": tcs,
            }
            msg_extra = getattr(msg, "model_extra", None) or {}
            for k in ("extra_content", "thought_signature"):
                if k in msg_extra:
                    assistant_msg[k] = msg_extra[k]
            messages.append(assistant_msg)

            for tc, tc_dict in tc_pairs:
                name = tc_dict["function"]["name"]
                try:
                    args = json.loads(tc.function.arguments or "{}")
                    if not isinstance(args, dict):
                        args = {}
                except Exception:
                    args = {}

                args_preview = json.dumps(args, ensure_ascii=False)[:120].replace("\n", "\\n")
                console.print(Text(f"→ {name}({args_preview})", style="dim"))

                key = canonical_tool_key(name, args, fs_version)
                t0 = time.time()

                if key in call_counts:
                    call_counts[key] += 1
                    duplicate_total += 1
                    cached = call_results.get(key, "(нет сохранённого результата)")
                    result = (
                        f"ПОВТОРНЫЙ ВЫЗОВ {name} с теми же аргументами "
                        f"(повтор №{call_counts[key] - 1}). НЕ ПОВТОРЯЙ его. "
                        f"Ранее полученный результат:\n{_truncate_text(cached, 1500)}"
                    )
                    cancelled = False
                else:
                    call_counts[key] = 1
                    result, cancelled = execute_tool(cfg, name, args, confirm_tools=True)
                    if not cancelled:
                        call_results[key] = result

                    if name == "write_file" and result.startswith("OK:") and not cancelled:
                        content_len = len(args.get("content", "") or "")
                        compact_args = {
                            "path": normalize_rel_path(args.get("path", "")),
                            "content": f"[{content_len} chars omitted, written]",
                        }
                        tc_dict["function"]["arguments"] = json.dumps(compact_args, ensure_ascii=False)
                        fs_version += 1
                        for k in list(call_counts.keys()):
                            if k.startswith("run_command:"):
                                call_counts.pop(k, None)
                                call_results.pop(k, None)
                    elif name == "run_command" and not cancelled:
                        fs_version += 1

                res_preview = result[:220].replace("\n", " | ")
                console.print(Text(f"← {res_preview} ({time.time() - t0:.2f}s)", style="dim"))

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })

                if cancelled:
                    cancelled_any = True
                    break

            if cancelled_any:
                break
            continue

        else:
            final_text = msg.content or ""
            messages.append({"role": "assistant", "content": final_text})
            console.print(Text(f"шаг {step + 1}: {step_time:.2f}s", style="dim"))
            break

    if not final_text and not cancelled_any:
        try:
            resp = call_api(False)
            usage = getattr(resp, "usage", None)
            if usage:
                total_in += getattr(usage, "prompt_tokens", 0) or 0
                total_out += getattr(usage, "completion_tokens", 0) or 0
            final_text = resp.choices[0].message.content or ""
            if final_text:
                messages.append({"role": "assistant", "content": final_text})
        except Exception as e:
            console.print(f"[yellow]Финальный ответ не получен: {e}[/yellow]")

    if total_in or total_out:
        console.print(
            Text(
                f"Токены: in={total_in} out={total_out} | итого агент: {time.time() - turn_start:.2f}s",
                style="dim",
            )
        )
    else:
        console.print(Text(f"Итого агент: {time.time() - turn_start:.2f}s", style="dim"))

    return final_text, cancelled_any


def main():
    cfg = load_config()
    messages: list[dict] = []
    input_history: list[str] = []

    def reset_messages():
        messages.clear()
        messages.append({"role": "system", "content": build_system_prompt(cfg)})

    reset_messages()
    console.clear()
    print_header(cfg)

    providers = get_all_providers(cfg)
    if not any(cfg["keys"].get(pid) for pid in ("gemini", "groq") if pid in providers):
        console.print("[yellow]Первый запуск — вставь хотя бы один бесплатный ключ:[/yellow]")
        configure_keys(cfg)

    while True:
        providers = get_all_providers(cfg)
        pid = cfg["active_provider"]
        provider = providers.get(pid)
        if not provider:
            console.print(f"[red]Провайдер {pid} не найден. Выбери /model.[/red]")
            continue
        model = cfg["active_models"].get(pid, "?")
        ctx_count = max(len(messages) - 1, 0)
        tok_est = estimate_tokens(messages)

        try:
            console.print(Text(f"\n[{pid} | {model} | ctx:{ctx_count} (~{tok_est} tok)]", style="dim"))
            user_input = ask_path_with_history("> ", input_history)
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Сессия завершена.[/dim]")
            break

        if user_input is None:
            break
        user_input = user_input.strip()
        if not user_input:
            continue

        input_history.append(user_input)
        if len(input_history) > MAX_INPUT_HISTORY:
            input_history = input_history[-MAX_INPUT_HISTORY:]

        if user_input.startswith("/"):
            cmd = user_input.lower()
            if cmd == "/exit":
                break
            elif cmd == "/keys":
                configure_keys(cfg)
            elif cmd == "/links":
                show_links()
            elif cmd == "/model":
                select_model(cfg)
            elif cmd == "/agent":
                toggle_agent(cfg)
                reset_messages()
                console.clear()
                print_header(cfg)
            elif cmd == "/provider":
                manage_providers(cfg)
            elif cmd == "/usage":
                show_usage(cfg)
            elif cmd == "/new":
                reset_messages()
                console.clear()
                print_header(cfg)
                console.print("[yellow]Новый чат создан.[/yellow]")
            elif cmd == "/clear":
                reset_messages()
                console.clear()
                print_header(cfg)
                console.print("[yellow]Контекст очищен.[/yellow]")
            else:
                console.print("[red]Неизвестная команда. Доступны: /model, /keys, /links, /agent, /provider, /usage, /new, /clear, /exit[/red]")
            continue

        api_key = cfg["keys"].get(pid) or provider.get("api_key", "")
        if not api_key:
            console.print(
                f"[red]Нет ключа для {provider['name']}.[/red] Введи [bold]/keys[/bold] или добавь ключ через /provider."
            )
            continue

        messages.append({"role": "user", "content": user_input})
        trim_messages(messages)
        start_time = time.time()

        try:
            if cfg["agent"].get("enabled"):
                console.print("[dim]Агент работает...[/dim]")
                try:
                    final, cancelled = run_agent_turn(cfg, provider, model, api_key, messages)
                except KeyboardInterrupt:
                    console.print("\n[yellow]Агент прерван.[/yellow]")
                    remove_last_user_turn(messages)
                    continue

                if cancelled:
                    msg = final or "Действие отменено пользователем."
                    collapse_agent_trace(messages, msg)
                    console.print(f"[yellow]{msg}[/yellow]")
                elif final:
                    collapse_agent_trace(messages, final)
                    console.print(Panel(
                        Markdown(final),
                        title=f"[bold blue]{provider['name']}[/bold blue]",
                        subtitle=f"[dim]{time.time() - start_time:.1f}s[/dim]",
                        border_style="blue",
                        width=console.width,
                    ))
                else:
                    fallback = "(агент не дал финального ответа)"
                    collapse_agent_trace(messages, fallback)
                    console.print(f"[yellow]{fallback}[/yellow]")
            else:
                client = get_client(provider["base_url"], api_key)
                stream_kwargs = dict(model=model, messages=messages, stream=True)
                try:
                    stream = client.chat.completions.create(
                        **stream_kwargs,
                        stream_options={"include_usage": True},
                    )
                except Exception:
                    stream = client.chat.completions.create(**stream_kwargs)

                full_reply = ""
                console.print()
                with Live(
                    Panel("...", title=f"[bold blue]{provider['name']}[/bold blue]", border_style="blue", width=console.width),
                    console=console,
                    refresh_per_second=12,
                ) as live:
                    for chunk in stream:
                        delta = chunk.choices[0].delta.content or ""
                        if delta:
                            full_reply += delta
                            live.update(
                                Panel(
                                    Markdown(full_reply),
                                    title=f"[bold blue]{provider['name']}[/bold blue]",
                                    subtitle=f"[dim]{time.time() - start_time:.1f}s[/dim]",
                                    border_style="blue",
                                    width=console.width,
                                )
                            )
                messages.append({"role": "assistant", "content": full_reply})
        except KeyboardInterrupt:
            console.print("\n[yellow]Прервано.[/yellow]")
            remove_last_user_turn(messages)
        except Exception as e:
            remove_last_user_turn(messages)
            err = str(e)
            hint = ""
            if "429" in err:
                hint = "\n\nСовет: переключись на Gemini через /model или подожди минуту (лимит TPM Groq)."
            console.print(Panel(
                f"[bold red]Ошибка запроса:[/bold red]\n{e}{hint}",
                border_style="red",
                width=console.width,
            ))


if __name__ == "__main__":
    main()
