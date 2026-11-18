"""Check a downstream dataset against an EEG foundation model's stated pretraining corpus, using the audit in
docs/pretraining_overlap_eeg_fm.json.

    from overlap_check import check_pretraining_overlap
    check_pretraining_overlap("LaBraM", "PhysioNet EEGMMIDB")   # -> "in-corpus"

Labels, as in the paper:
  in-corpus        the dataset is in the model's own pretraining list
  same collection  a TUH sub-corpus (TUAB, TUEV, TUSL, TUAR, TUSZ, TUEP) while pretraining used TUH data ("PARTIAL" in the audit)
  held-out         not found in the stated corpus (a sibling release such as SEED-V next to SEED counts as held-out)
  unclear          the model's corpus is not enumerated, or the model was not audited
The audit's own label for a reported (model, dataset) result takes precedence. Model and dataset names are matched
case-insensitively, ignoring spaces, hyphens, underscores, dots and slashes, against the audit's names and the aliases
below. The check works on names only: it cannot detect unlisted, renamed or re-recorded data.

Command line: python overlap_check.py <model> <dataset>     (no arguments: run the self-test)
"""
import functools, json, os, re, sys

AUDIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs", "pretraining_overlap_eeg_fm.json")
TUH = {"TUAB", "TUEV", "TUSL", "TUAR", "TUSZ", "TUEP"}
# spellings that do not occur verbatim in the audit; keys are the audit's canonical dataset names
ALIASES = {
    "EEGMMIDB": ["PhysioNet EEGMMIDB", "PhysioNet MI", "PhysioNet motor imagery", "PhysioMI", "EEG Motor Movement/Imagery",
                 "EEG Motor Movement/Imagery Dataset", "EEGBCI", "MMIDB"],
    "Siena": ["Siena Scalp EEG", "Siena Scalp EEG Database"],
    "CHB-MIT": ["CHB-MIT Scalp EEG", "CHB-MIT Scalp EEG Database"],
    "TUEG": ["TUH", "TUH EEG", "TUH EEG Corpus", "Temple University Hospital EEG Corpus"],
    "TUAB": ["TUH Abnormal", "TUH EEG Abnormal Corpus"], "TUEV": ["TUH Events", "TUH EEG Events"],
    "TUSZ": ["TUH Seizure", "TUH EEG Seizure Corpus"], "TUAR": ["TUH Artifact"], "TUSL": ["TUH Slowing"], "TUEP": ["TUH Epilepsy"],
    "KaggleERN": ["Inria BCI Challenge", "Kaggle ERN"],
    "BCIC-IV-1": ["BCI Competition IV-1"], "BCIC-IV-2a": ["BCI Competition IV 2a", "BNCI2014-001"],
    "BCIC-IV-2b": ["BCI Competition IV 2b", "BNCI2014-004"],
    "Sleep-EDFx": ["Sleep-EDF", "Sleep-EDF Expanded", "SleepEDF"],
}
LABEL = {"IN": "in-corpus", "IN-CORPUS": "in-corpus", "PARTIAL": "same collection", "HELD-OUT": "held-out",
         "RELATED": "held-out", "UNCLEAR": "unclear", "I": "in-corpus", "P": "same collection", "H": "held-out", "?": "unclear"}


def _norm(s):
    return re.sub(r"[\s\-_./]+", "", str(s).lower())


def _label(code):
    """Audit codes, including the 'authors claim exclusion' (*) and 'sibling in corpus' (r) suffixes, -> paper label."""
    code = code.rstrip("*")
    if code not in LABEL and code.endswith("r"):
        code = code[:-1]
    return LABEL[code]


@functools.lru_cache(maxsize=None)
def _audit(path=AUDIT):
    d = json.load(open(path, encoding="utf-8"))
    models = d["models"] + d.get("additions", [])
    names = {}                                   # every dataset name in the audit -> its canonical name(s)
    for m in models:
        for x in m.get("downstream", []):
            for n in (x["name"], x["name"].split(" (")[0]):
                names.setdefault(_norm(n), set()).add(x["canon"])
    idx = {k: next(iter(v)) for k, v in names.items() if len(v) == 1}     # drop names that point to two datasets
    canon = ({x["canon"] for m in models for x in m.get("downstream", [])} | {k for m in models for k in m.get("pretrain_canon", {})}
             | {v["dataset"] for v in d.get("dataset_view", [])} | set(ALIASES))
    idx.update({_norm(c): c for c in canon})                              # canonical names always win
    idx.update({_norm(a): c for c, al in ALIASES.items() for a in al})
    return d, models, idx


def _model(name, d, models):
    q = _norm(name)
    for m in models:
        if q in {_norm(m["key"]), _norm(m["name"]), _norm(m["name"].split(" (")[0])}:
            return m
    for entry in d.get("not_audited", []):
        if q in {_norm(n) for n in entry[0].split(" (")[0].split(",")}:
            return None
    raise KeyError(f"model {name!r} is not in the audit")


def check_pretraining_overlap(model_name, dataset_name, audit=AUDIT):
    """Return 'in-corpus', 'same collection', 'held-out' or 'unclear' for dataset_name under model_name's stated corpus."""
    d, models, idx = _audit(audit)
    m = _model(model_name, d, models)
    if m is None:                                                         # listed as not audited
        return "unclear"
    q = _norm(dataset_name)
    c = idx.get(q, dataset_name)
    # 1. the audit's own label for this (model, dataset) result: exact name, then name before "(", then canonical name
    rows = m.get("downstream", [])
    for key in (lambda x: _norm(x["name"]), lambda x: _norm(x["name"].split(" (")[0])):
        for x in rows:
            if key(x) == q:
                return LABEL[x["label"]]
    for k, v in m.get("downstream_marks", {}).items():                   # the three later additions use letter marks
        if _norm(k) == q or idx.get(_norm(k)) == c:
            return _label(v)
    for x in rows:
        if x["canon"] == c:
            return LABEL[x["label"]]
    # 2. the model's canonicalised pretraining corpus
    pc = m.get("pretrain_canon", {})
    if c in pc:
        return _label(pc[c])
    # 3. its pretraining list as written, e.g. 'TUEP (591.22 h, subset of TUEG)'
    for item in m.get("pretrain_list", []):
        for frag in re.split(r"[=(),:;\[\]]", item):
            f = _norm(frag)
            if f and (f == q or idx.get(f) == c):
                return "in-corpus"
    # 4. a TUH sub-corpus while the model pretrained on TUH data
    tuh = "TUEG" in pc or any(_label(pc[t]) == "same collection" for t in TUH if t in pc)
    if tuh and c == "TUEG":
        return "in-corpus"
    if tuh and c in TUH:
        return "same collection"
    # 5. corpus not enumerated: the audit marks every EEG result of this model unclear
    labs = [x["label"] for x in rows if not x.get("non_eeg")]
    if labs and all(lab == "UNCLEAR" for lab in labs):
        return "unclear"
    return "held-out"


def _self_test():
    t = check_pretraining_overlap
    assert t("LaBraM", "PhysioNet EEGMMIDB") == "in-corpus"
    assert t("labram", "eeg motor movement/imagery") == "in-corpus"
    assert t("CBraMod", "TUAB") == "same collection"
    assert t("CBraMod", "PhysioNet-MI") == "held-out"
    assert t("CBraMod", "Cho2017") == "held-out"
    assert t("LaBraM", "Siena Scalp EEG Database") == "in-corpus"
    assert t("LaBraM", "CHB-MIT") == "held-out"
    assert t("LaBraM", "TUEP") == "in-corpus"            # in its pretraining list, though not one of its audited results
    assert t("CBraMod", "TUEP") == "same collection"
    assert t("BENDR", "TUEV") == "same collection"
    assert t("BIOT", "TUAB") == "held-out"
    assert t("LaBraM", "SEED-V") == "held-out"           # sibling release; flagged in the audit table
    assert t("Uni-NTFM", "SEED") == "in-corpus"          # the audit's inference: subject count and labels match SEED-V
    assert t("NeuroLM", "SEED") == "held-out"
    assert t("EEGPT/BrainGPT (Yue et al.)", "DEAP") == "unclear"
    assert t("NOMAD-EEG", "TUEV") == "in-corpus"
    assert t("Gram", "TUAB") == "unclear"                 # listed as not audited
    try:
        t("NoSuchModel", "TUAB"); raise AssertionError("unknown model must raise")
    except KeyError:
        pass
    # every audited result gets its audit label back, and the totals are the paper's (142 EEG results: 1 / 32 / 93 / 16)
    d, _, _ = _audit(AUDIT)
    tally = {}
    for m in d["models"]:
        for x in m["downstream"]:
            got = t(m["name"], x["name"])
            assert got == LABEL[x["label"]], (m["name"], x["name"], got, x["label"])
            if not x["non_eeg"]:
                tally[got] = tally.get(got, 0) + 1
    want = {"in-corpus": 1, "same collection": 32, "held-out": 93, "unclear": 16}
    assert tally == want, tally
    print(f"overlap_check self-test OK: 17 spot checks; {sum(tally.values())} audited EEG results reproduced {tally}")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        try:
            print(check_pretraining_overlap(sys.argv[1], sys.argv[2]))
        except KeyError as e:
            sys.exit(str(e))
    elif len(sys.argv) == 1:
        _self_test()
    else:
        sys.exit("usage: python overlap_check.py <model> <dataset>")
