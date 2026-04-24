"""
cli.py - Rich terminal CLI for the RAG Support Bot

Usage:
  python cli.py                      # interactive chat mode
  python cli.py --ingest docs/x.pdf  # ingest a PDF
  python cli.py --stats              # show KB stats
  python cli.py --tickets            # list HITL tickets
  python cli.py --resolve <ID>       # resolve a ticket
"""
import argparse
import sys
import uuid

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown
from rich.prompt import Prompt
from rich import box

from config import config
from ingestion import ingest_pdf, get_collection_stats, clear_knowledge_base
from graph import run_query
from hitl import list_pending_tickets, list_all_tickets, resolve_ticket

console = Console()

BANNER = """
╔═══════════════════════════════════════════════════════════╗
║        RAG Customer Support Assistant  🤖                 ║
║        Powered by LangGraph + ChromaDB + OpenAI           ║
╚═══════════════════════════════════════════════════════════╝
"""


def show_banner():
    console.print(BANNER, style="bold cyan")


def chat_mode():
    """Interactive chat loop."""
    show_banner()
    console.print(
        "[bold green]Type your question below. Type 'quit' or 'exit' to stop.[/bold green]\n"
    )

    session_id = str(uuid.uuid4())[:8]
    console.print(f"[dim]Session ID: {session_id}[/dim]\n")

    while True:
        try:
            user_input = Prompt.ask("[bold blue]You[/bold blue]")
        except (KeyboardInterrupt, EOFError):
            console.print("\n[yellow]Goodbye! 👋[/yellow]")
            break

        if user_input.strip().lower() in ("quit", "exit", "bye"):
            console.print("[yellow]Goodbye! 👋[/yellow]")
            break

        if not user_input.strip():
            continue

        with console.status("[bold cyan]Thinking...[/bold cyan]", spinner="dots"):
            try:
                result = run_query(user_input, session_id=session_id)
            except Exception as e:
                console.print(f"[bold red]Error: {e}[/bold red]")
                continue

        # Display answer
        intent_color = {
            "greeting": "green", "faq": "blue", "product": "cyan",
            "policy": "magenta", "escalate": "red", "general": "white",
        }.get(result["intent"], "white")

        meta = (
            f"[dim]Intent: [{intent_color}]{result['intent']}[/{intent_color}] | "
            f"Confidence: {result['confidence']:.2f} | "
            f"Escalated: {'🔴 Yes' if result['escalated'] else '🟢 No'}[/dim]"
        )

        if result["escalated"]:
            panel_style = "bold red"
            title = "🎫 Escalated to Human Agent"
        else:
            panel_style = "bold green"
            title = "🤖 Assistant"

        console.print(
            Panel(
                Markdown(result["answer"]),
                title=title,
                subtitle=meta,
                border_style=panel_style,
                padding=(1, 2),
            )
        )

        if result["ticket_id"]:
            console.print(
                f"[bold yellow]  Ticket ID: {result['ticket_id']}[/bold yellow]\n"
            )

        console.print()


def cmd_ingest(pdf_path: str):
    """Ingest a PDF into the knowledge base."""
    console.print(f"[bold cyan]Ingesting: {pdf_path}[/bold cyan]")
    with console.status("Processing...", spinner="dots"):
        try:
            n = ingest_pdf(pdf_path)
        except FileNotFoundError as e:
            console.print(f"[red]{e}[/red]")
            sys.exit(1)
    console.print(f"[bold green]✓ Done. {n} new chunks stored.[/bold green]")


def cmd_stats():
    """Show knowledge base statistics."""
    stats = get_collection_stats()
    table = Table(title="Knowledge Base Stats", box=box.ROUNDED, border_style="cyan")
    table.add_column("Property", style="bold")
    table.add_column("Value")
    for k, v in stats.items():
        table.add_row(str(k), str(v))
    console.print(table)


def cmd_tickets(pending_only: bool = False):
    """List HITL tickets."""
    tickets = list_pending_tickets() if pending_only else list_all_tickets()
    if not tickets:
        console.print("[yellow]No tickets found.[/yellow]")
        return

    table = Table(
        title=f"HITL Tickets ({'Pending' if pending_only else 'All'})",
        box=box.ROUNDED,
        border_style="yellow",
    )
    table.add_column("Ticket ID", style="bold")
    table.add_column("Status")
    table.add_column("Query", max_width=40)
    table.add_column("Reason", max_width=30)
    table.add_column("Timestamp")

    for t in tickets:
        status_color = "green" if t["status"] == "resolved" else "red"
        table.add_row(
            t["ticket_id"],
            f"[{status_color}]{t['status']}[/{status_color}]",
            t["query"][:40],
            t.get("escalation_reason", "")[:30],
            t["timestamp"][:19],
        )
    console.print(table)


def cmd_resolve(ticket_id: str):
    """Resolve a HITL ticket."""
    console.print(f"[bold]Resolving ticket: {ticket_id}[/bold]")
    human_response = Prompt.ask("Enter your response for the customer")
    success = resolve_ticket(ticket_id.upper(), human_response)
    if success:
        console.print(f"[bold green]✓ Ticket {ticket_id} resolved.[/bold green]")
    else:
        console.print(f"[red]Ticket {ticket_id} not found.[/red]")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="RAG Customer Support Bot CLI")
    parser.add_argument("--ingest", metavar="PDF_PATH", help="Ingest a PDF file")
    parser.add_argument("--stats", action="store_true", help="Show KB stats")
    parser.add_argument(
        "--tickets", action="store_true", help="List all HITL tickets"
    )
    parser.add_argument(
        "--pending", action="store_true", help="List pending HITL tickets only"
    )
    parser.add_argument("--resolve", metavar="TICKET_ID", help="Resolve a HITL ticket")
    parser.add_argument("--clear", action="store_true", help="Clear knowledge base")

    args = parser.parse_args()

    if args.ingest:
        cmd_ingest(args.ingest)
    elif args.stats:
        cmd_stats()
    elif args.tickets:
        cmd_tickets(pending_only=False)
    elif args.pending:
        cmd_tickets(pending_only=True)
    elif args.resolve:
        cmd_resolve(args.resolve)
    elif args.clear:
        if Prompt.ask("[red]Clear entire knowledge base?[/red] (yes/no)") == "yes":
            clear_knowledge_base()
            console.print("[green]Cleared.[/green]")
    else:
        chat_mode()


if __name__ == "__main__":
    main()
