from roman_robust.study import WordNB, apply, deduplicate, run_study
from roman_robust.variants import ALTERNATIVE, CANONICAL, GROUPS, coverage, normalise, swap_variants


def test_variant_groups_are_consistent():
    for g in GROUPS:
        assert len(g) >= 2 and len(set(g)) == len(g)
        for w in g:
            assert CANONICAL[w] == g[0] and ALTERNATIVE[w] in g and ALTERNATIVE[w] != w


def test_swap_changes_spelling_and_normalise_undoes_it():
    text = "Ye product bohat acha hai, nahi?"
    swapped = swap_variants(text)
    assert swapped != text
    assert normalise(swapped) == normalise(text) == "yeh product bohat acha hai, nahi?"
    assert normalise("bohottttt achaaaa") == "bohat acha"  # repeats cut, doubled letter undone, then mapped


def test_coverage_and_apply():
    assert coverage(["bohat acha", "xyz"]) == 2 / 3
    assert apply("clean", "Acha") == "Acha"
    assert apply("variant_swap", "acha") == "achha"


def test_deduplicate_drops_conflicts():
    rows = [("Acha hai", "positive"), ("acha  hai", "positive"), ("theek", "neutral"), ("Theek", "negative"), ("bura", "negative")]
    kept, stats = deduplicate(rows)
    assert stats == {"rows_in": 5, "unique_texts": 3, "conflicting_label_texts_dropped": 1, "rows_kept": 2}
    assert sorted(lab for _, lab in kept) == ["negative", "positive"]


def test_word_nb_learns():
    rows = [("acha bohat", "positive")] * 6 + [("bura bakwas", "negative")] * 6
    m = WordNB().fit(rows)
    assert m.predict(["bohat acha", "bakwas"]) == ["positive", "negative"]


def test_study_runs_end_to_end(tmp_path):
    csv = tmp_path / "d.csv"
    lines = ["comment,sentiment"]
    for i in range(30):
        lines += [f"bohat acha product {i},Positive", f"bilkul bakwas cheez {i},Negative", f"theek hai shayad {i},Neutral"]
    lines.append("bohat acha product 0,Neative")  # conflicting label for an existing text
    csv.write_text("\n".join(lines), encoding="utf-8")
    res = run_study(str(csv), str(tmp_path / "out"), seeds=(17, 18), n_boot=20, log=lambda *_: None)
    assert res["meta"]["dedup"]["conflicting_label_texts_dropped"] == 1
    assert {s["condition"] for s in res["summary"]} >= {"clean", "variant_swap"}
    assert (tmp_path / "out" / "summary.csv").exists()
    clean = [s for s in res["summary"] if s["condition"] == "clean" and s["model"] == "word_nb" and not s["normalised"]][0]
    assert clean["macro_f1_mean"] > 0.9


def test_llm_baseline_with_a_fake_model(tmp_path):
    import importlib.util, sys
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("llm_baseline", Path(__file__).parents[1] / "scripts" / "llm_baseline.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    assert mod.parse_label("Positive.") == "positive"
    assert mod.parse_label("The sentiment is negative") == "negative"
    assert mod.parse_label("it could be positive or negative") == "unparsed"
    csv = tmp_path / "d.csv"
    lines = ["comment,sentiment"]
    for i in range(40):
        lines += [f"bohat acha {i},Positive", f"bakwas {i},Negative", f"theek {i},Neutral"]
    csv.write_text("\n".join(lines), encoding="utf-8")
    fake = lambda model, prompt, host: "positive" if "ach" in prompt else ("negative" if "bakwas" in prompt or "bkws" in prompt else "neutral")
    out = tmp_path / "o"
    mod.main(["--data", str(csv), "--models", "fake", "--n", "30", "--out", str(out)], chat=fake)
    rows = (out / "llm_runs.jsonl").read_text().splitlines()
    assert len(rows) == 3 * len(mod.sample_test(str(csv), 30))
    mod.main(["--data", str(csv), "--models", "fake", "--n", "30", "--out", str(out)], chat=fake)  # resume: nothing new
    assert len((out / "llm_runs.jsonl").read_text().splitlines()) == len(rows)
    assert (out / "llm_summary.csv").exists()
