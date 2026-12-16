"""Generate all LaTeX tables, figures, and macros for the Memory manuscript from saved JSON results."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run_mod(name: str, filename: str) -> None:
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()


if __name__ == "__main__":
    run_mod("procedure", "make_procedure.py")
    run_mod("encompassing", "make_encompassing.py")
    run_mod("gpt55", "make_gpt55.py")
    run_mod("critical", "make_critical.py")
    run_mod("revision", "make_revision.py")
    run_mod("heldout", "make_heldout.py")
    run_mod("matched_fwl", "make_matched_fwl.py")
    run_mod("supplement", "make_supplement.py")
    # After the tables, which cite the model cards. The reproduction package copies the generators without the
    # manuscript text or this check, so it runs only in the manuscript.
    if (HERE / "citation_order.py").is_file():
        run_mod("citation_order", "citation_order.py")
