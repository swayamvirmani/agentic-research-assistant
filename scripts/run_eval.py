#!/usr/bin/env python3
"""
Evaluation runner — measures RAG + agent quality.

Usage:
  python scripts/run_eval.py --dataset data/eval_dataset.json
  python scripts/run_eval.py --auto-generate --n 20
"""

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import typer
from rich.console import Console

app = typer.Typer(name="ara-eval", help="Run RAGAS evaluation")
console = Console()


@app.command()
def main(
    dataset: Path = typer.Option(None, help="Path to eval dataset JSON"),
    auto_generate: bool = typer.Option(False, help="Auto-generate eval dataset from indexed docs"),
    n: int = typer.Option(20, help="Number of samples for auto-generation"),
    output: Path = typer.Option(Path("eval_results.json"), help="Output path for results"),
):
    """Run end-to-end RAGAS evaluation of the research pipeline."""
    console.print("\n[bold cyan]🧪 Agentic Research Assistant — Evaluation[/bold cyan]\n")

    from utils.metrics import RAGASEvaluator, EvalSample
    from agents.orchestrator import MultiAgentOrchestrator
    from rag.pipeline import RAGPipeline

    pipeline = RAGPipeline()
    evaluator = RAGASEvaluator()

    if auto_generate:
        console.print(f"[cyan]Auto-generating {n} evaluation samples...[/cyan]")
        samples = _auto_generate_samples(pipeline, n)
    elif dataset and dataset.exists():
        samples = evaluator.load_dataset(str(dataset))
        console.print(f"[cyan]Loaded {len(samples)} samples from {dataset}[/cyan]")
    else:
        console.print("[yellow]No dataset provided. Using built-in demo samples.[/yellow]")
        samples = _demo_samples()

    # Run pipeline on samples that don't have answers yet
    orchestrator = MultiAgentOrchestrator(rag_pipeline=pipeline)
    samples_needing_answers = [s for s in samples if not s.answer]

    if samples_needing_answers:
        console.print(f"\n[cyan]Running pipeline on {len(samples_needing_answers)} samples...[/cyan]")
        for sample in samples_needing_answers:
            try:
                result = asyncio.run(orchestrator.arun(sample.question))
                sample.answer = result["answer"]
                sample.contexts = [c.get("excerpt", "") for c in result.get("citations", [])]
            except Exception as e:
                console.print(f"[red]Pipeline failed for: {sample.question[:50]} — {e}[/red]")

    # Evaluate
    console.print("\n[cyan]Running RAGAS evaluation...[/cyan]")
    result = evaluator.evaluate(samples)

    # Report
    evaluator.report(result)
    evaluator.save_results(result, str(output))
    console.print(f"\n[green]✓ Results saved to {output}[/green]\n")


def _auto_generate_samples(pipeline, n: int) -> list:
    """Generate eval questions from indexed documents using LLM."""
    from models.llm import Message, get_llm
    from utils.metrics import EvalSample

    if pipeline.retriever.chunk_count == 0:
        console.print("[red]No documents indexed. Falling back to demo samples.[/red]")
        return _demo_samples()

    llm = get_llm(temperature=0.7)
    # Sample random chunks
    import random
    chunks = pipeline.retriever._chunks
    sampled = random.sample(chunks, min(n, len(chunks)))

    samples = []
    for chunk in sampled:
        result = llm.json_chat([
            Message("user", f"""Given this text, generate a question and ground truth answer.
Return JSON: {{"question": "...", "ground_truth": "..."}}

Text: {chunk.text[:500]}""")
        ])
        if result.get("question"):
            samples.append(EvalSample(
                question=result["question"],
                answer="",  # will be filled by pipeline
                contexts=[chunk.text],
                ground_truth=result.get("ground_truth", ""),
            ))

    return samples


def _demo_samples():
    """Built-in demo evaluation samples."""
    from utils.metrics import EvalSample
    return [
        EvalSample(
            question="What is the attention mechanism in transformers?",
            answer="",
            contexts=[],
            ground_truth="Attention allows models to weigh the importance of different input tokens.",
        ),
        EvalSample(
            question="What is retrieval-augmented generation?",
            answer="",
            contexts=[],
            ground_truth="RAG combines retrieval from a knowledge base with language model generation.",
        ),
    ]


if __name__ == "__main__":
    app()
