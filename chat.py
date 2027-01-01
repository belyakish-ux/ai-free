import json
import os
import time
from openai import OpenAI
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text

console = Console()
CONFIG_FILE = "config.json"

PROVIDERS = {
    "gemini": {
        "name": "Google Gemini",
        "base_url": "https://" + "generativelanguage" + "about:sanitized",
        "key_url": "https://" + "aistudio" + "about:sanitized",
        "models": ["gemini-2.5-flash", "gemini-2.5-pro", "gemma-3-27b-it"],
    },
    "groq": {
        "name": "Groq Cloud",
        "base_url": "https://" + "api" + "about:sanitized",
        "key_url": "https://" + "console" + "about:sanitized",
        "models": ["llama-3.3-70b-versatile", "qwen-qwq-32b", "deepseek-r1-distill-llama-70b"],
    },
    "mistral": {
        "name": "Mistral AI",
        "base_url": "https://" + "api" + ".mistral.ai/v1",
        "key_url": "https://" + "console" + ".mistral.ai/api-keys",
        "models": ["mistral-small-latest", "codestral-latest", "mistral-large-latest"],
    },
}


def load_config() -> dict:
    default_cfg = {
        "active_provider": "gemini",
        "active_models": {
            "gemini": "gemini-2.5-flash",
            "groq": "llama-3.3-70b-versatile",
            "mistral": "mistral-small-latest",
        },
        "keys": {"gemini": "", "groq": "", "mistral": ""},
    }
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if content:
                    data = json.loads(content)
                    # Мягкая миграция, если конфиг от старой версии
                    for k, v in default_cfg.items():
                        if k not in data:
                            data[k] = v
                    return data
        except json.JSONDecodeError:
            pass
    return default_cfg


def save_config(cfg: dict):
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)


def show_links():
    table = Table(title="Где взять бесплатные API-ключи (Ctrl + клик по ссылке)", border_style="cyan")
    table.add_column("Провайдер", style="bold white")
    table.add_column("Прямая ссылка на создание ключа", style="blue underline")
    table.add_column("Бесплатный лимит", style="green")

    limits = {
        "gemini": "до 15 RPM / 1500 RPD (без карты)",
        "groq": "до 10 RPM / 100 RPD (сверхбыстрый)",
        "mistral": "1 RPS / 4M токенов в мес.",
    }
    for pid, info in PROVIDERS.items():
        table.add_row(info["name"], f"[link={info['key_url']}]{info['key_url']}[/link]", limits[pid])
    console.print(table)


def configure_keys(cfg: dict):
    show_links()
    console.print("\n[bold cyan]Ввод API-ключей[/bold cyan] [dim](нажми Enter, чтобы оставить без изменений)[/dim]:")
    for pid, info in PROVIDERS.items():
        current = cfg["keys"].get(pid, "")
        masked = f"{current[:6]}...{current[-4:]}" if len(current) > 10 else ("задан" if current else "пусто")
        new_val = Prompt.ask(f"  [yellow]{info['name']}[/yellow] [{masked}]", default="")
        if new_val.strip():
            cfg["keys"][pid] = new_val.strip()
    save_config(cfg)
    console.print("[bold green]✓ Настройки сохранены в config.json[/bold green]\n")


def select_model(cfg: dict):
    table = Table(title="Доступные провайдеры и модели", border_style="magenta")
    table.add_column("ID", style="bold cyan")
    table.add_column("Провайдер", style="white")
    table.add_column("Ключ", justify="center")
    table.add_column("Текущая модель", style="yellow")

    for pid, info in PROVIDERS.items():
        has_key = "[green]● OK[/green]" if cfg["keys"].get(pid) else "[red]○ Нет[/red]"
        marker = " ◀" if cfg["active_provider"] == pid else ""
        table.add_row(f"{pid}{marker}", info["name"], has_key, cfg["active_models"][pid])

    console.print(table)
    pid = Prompt.ask("Выбери провайдера", choices=list(PROVIDERS.keys()), default=cfg["active_provider"])
    cfg["active_provider"] = pid

    models = PROVIDERS[pid]["models"]
    console.print(f"\n[bold cyan]Модели для {PROVIDERS[pid]['name']}:[/bold cyan]")
    for idx, m in enumerate(models, 1):
        console.print(f"  [bold]{idx}.[/bold] {m}")

    m_choice = Prompt.ask(
        "Выбери номер модели или введи название вручную",
        default="1",
    )
    if m_choice.isdigit() and 1 <= int(m_choice) <= len(models):
        cfg["active_models"][pid] = models[int(m_choice) - 1]
    elif m_choice.strip():
        cfg["active_models"][pid] = m_choice.strip()

    save_config(cfg)
    console.print(f"[bold green]✓ Активна модель:[/bold green] {PROVIDERS[pid]['name']} → [yellow]{cfg['active_models'][pid]}[/yellow]\n")


def render_banner(cfg: dict):
    pid = cfg["active_provider"]
    model = cfg["active_models"][pid]
    has_key = bool(cfg["keys"].get(pid))
    status = "[green]API ключ подключён[/green]" if has_key else "[red]Требуется API ключ (/keys)[/red]"

    header = Text.from_markup(
        f"[bold white]AI-FREE CLI[/bold white] [dim]v2.0[/dim]\n"
        f"Провайдер: [bold cyan]{PROVIDERS[pid]['name']}[/bold cyan]  |  "
        f"Модель: [bold yellow]{model}[/bold yellow]  |  {status}\n"
        f"[dim]Команды: /model • /keys • /links • /clear • /exit[/dim]"
    )
    console.print(Panel(header, border_style="bright_blue", padding=(0, 2)))


def main():
    cfg = load_config()
    system_prompt = {"role": "system", "content": "Ты полезный ИИ-ассистент в терминале. Отвечай чётко, структурированно и с примерами кода при необходимости."}
    messages = [system_prompt]

    console.clear()
    render_banner(cfg)

    if not any(cfg["keys"].values()):
        console.print("[yellow]Похоже, это первый запуск — давай добавим хотя бы один бесплатный ключ:[/yellow]")
        configure_keys(cfg)

    while True:
        pid = cfg["active_provider"]
        provider = PROVIDERS[pid]
        model = cfg["active_models"][pid]
        ctx_count = len(messages) - 1

        try:
            prompt_label = f"\n[dim][{pid} • {model} • ctx:{ctx_count}][/dim]\n[bold green]❯[/bold green] "
            user_input = console.input(prompt_label).strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Сессия завершена.[/dim]")
            break

        if not user_input:
            continue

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
            elif cmd == "/clear":
                messages = [system_prompt]
                console.clear()
                render_banner(cfg)
                console.print("[yellow]✓ Контекст диалога очищен.[/yellow]")
            else:
                console.print("[red]Неизвестная команда. Доступны: /model, /keys, /links, /clear, /exit[/red]")
            continue

        api_key = cfg["keys"].get(pid)
        if not api_key:
            console.print(f"[red]Нет ключа для {provider['name']}.[/red] Введи [bold]/keys[/bold] или открой: [link={provider['key_url']}]{provider['key_url']}[/link]")
            continue

        messages.append({"role": "user", "content": user_input})
        start_time = time.time()

        try:
            client = OpenAI(base_url=provider["base_url"], api_key=api_key)
            stream = client.chat.completions.create(
                model=model,
                messages=messages,
                stream=True,
            )

            full_reply = ""
            console.print()
            with Live(Panel("...", title=f"[bold blue]{provider['name']}[/bold blue]", border_style="blue"), console=console, refresh_per_second=12) as live:
                for chunk in stream:
                    delta = chunk.choices[0].delta.content or ""
                    if delta:
                        full_reply += delta
                        live.update(
                            Panel(
                                Markdown(full_reply),
                                title=f"[bold blue]{provider['name']}[/bold blue] [dim]({model})[/dim]",
                                subtitle=f"[dim]{time.time() - start_time:.1f}s[/dim]",
                                border_style="blue",
                            )
                        )

            messages.append({"role": "assistant", "content": full_reply})

        except Exception as e:
            messages.pop()
            console.print(Panel(f"[bold red]Ошибка запроса:[/bold red]\n{e}", border_style="red"))


if __name__ == "__main__":
    main()
