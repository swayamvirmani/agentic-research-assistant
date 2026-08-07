#!/usr/bin/env python3
"""
CLI script for ingesting documents into the knowledge base.

Usage:
  python scripts/ingest_docs.py --source ./data/papers/
  python scripts/ingest_docs.py --source paper.pdf
  python scripts/ingest_docs.py --source ./docs/ --glob "**/*.pdf"
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import typer
from rich.console import Console
from rich.table import Table
from rich.progress import track

app = typer.Typer(name="ara-ingest", help="Ingest documents into the knowledge base")
console = Console()


@app.command()
def main(
    source: Path = typer.Argument(..., help="File or directory to ingest"),
    glob: str = typer.Option("**/*", help="Glob pattern for directory ingestion"),
    collection: str = typer.Option("default", help="Collection name (stored as metadata)"),
    dry_run: bool = typer.Option(False, help="Show what would be ingested without doing it"),
):
    """Ingest documents into the Agentic Research Assistant knowledge base."""
    console.print(f"\n[bold cyan]🤖 Agentic Research Assistant — Document Ingestion[/bold cyan]\n")

    from rag.pipeline import RAGPipeline

    if not source.exists():
        console.print(f"[red]Error: {source} does not exist[/red]")
        raise typer.Exit(1)

    pipeline = RAGPipeline()
    metadata = {"collection": collection}

    if source.is_file():
        if dry_run:
            console.print(f"[yellow]DRY RUN: Would ingest {source}[/yellow]")
            return

        console.print(f"Ingesting [cyan]{source.name}[/cyan]...")
        result = pipeline.ingest_file(source, metadata)
        _print_result_table([result])

    else:
        # Directory ingestion
        supported = {".pdf", ".docx", ".txt", ".md", ".html", ".htm"}
        files = [f for f in sorted(source.glob(glob)) if f.suffix.lower() in supported and f.is_file()]

        if not files:
            console.print(f"[yellow]No supported files found in {source}[/yellow]")
            return

        console.print(f"Found [cyan]{len(files)}[/cyan] files to ingest\n")

        if dry_run:
            for f in files:
                console.print(f"  [yellow]DRY RUN:[/yellow] {f}")
            return

        results = []
        for file in track(files, description="Ingesting..."):
            try:
                result = pipeline.ingest_file(file, {**metadata, "filename": file.name})
                results.append(result)
            except Exception as e:
                results.append({"doc_id": "?", "status": "error", "chunks": 0, "error": str(e)})

        pipeline.retriever.save()
        _print_result_table(results)

    stats = pipeline.stats
    console.print(f"\n[green]✓[/green] Knowledge base now has [bold]{stats['total_chunks']}[/bold] chunks "
                  f"across [bold]{stats['total_documents']}[/bold] documents\n")


def _print_result_table(results: list[dict]):
    table = Table(title="Ingestion Results", show_header=True)
    table.add_column("Doc ID", style="dim")
    table.add_column("Status")
    table.add_column("Chunks", justify="right")

    for r in results:
        status = r.get("status", "?")
        color = "green" if status == "indexed" else "yellow" if status == "already_indexed" else "red"
        table.add_row(
            r.get("doc_id", "?")[:20],
            f"[{color}]{status}[/{color}]",
            str(r.get("chunks", 0)),
        )

    console.print(table)


if __name__ == "__main__":
    app()
