import re
from html import escape


EMAIL_RE = re.compile(r"(?<![\w.+-])[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.I)
PHONE_RE = re.compile(
    r"(?<!\d)(?:\+\d{1,3}[\s.-]?)?(?:\(?0\d\)?(?:[\s.-]?\d{2}){4})(?!\d)"
)
MATRICULE_RE = re.compile(
    r"\b(?:matricule|n(?:°|o)\.?\s*(?:de\s+)?(?:élève|etudiant|étudiant|carte)?"
    r"\s*:?\s*[A-Z0-9]{2,}[-/]?[A-Z0-9/-]*)\b",
    re.I,
)
NAMED_PERSON_RE = re.compile(
    r"\b(?:monsieur|madame|mme?|élève(?: nommé| appelée| appelé)?|"
    r"étudiant(?:e)?(?: nommé| appelée| appelé)?|nom(?:mé|mée)?|appelle)\s+"
    r"(?:[A-ZÀ-Ý][a-zà-ÿ]+(?:[-'][A-ZÀ-Ý]?[a-zà-ÿ]+)?"
    r"(?:\s+[A-ZÀ-Ý][a-zà-ÿ]+(?:[-'][A-ZÀ-Ý]?[a-zà-ÿ]+)?)?)",
)
STANDALONE_NAME_RE = re.compile(
    r"\b(?:M|Mme|Mr)\.?\s+[A-ZÀ-Ý][a-zà-ÿ]+(?:[-\s][A-ZÀ-Ý][a-zà-ÿ]+)?\b"
)


PATTERNS = (
    ("email", "Adresse e-mail", EMAIL_RE),
    ("telephone", "Numéro de téléphone", PHONE_RE),
    ("matricule", "Matricule", MATRICULE_RE),
    ("nom", "Nom de personne", re.compile(
        NAMED_PERSON_RE.pattern + "|" + STANDALONE_NAME_RE.pattern,
        re.I,
    )),
)

LABELS = {
    "email": "e-mail",
    "telephone": "téléphone",
    "matricule": "matricule",
    "nom": "nom",
}


def detect_personal_data(text):
    if not isinstance(text, str):
        return []

    matches = []
    for kind, label, pattern in PATTERNS:
        for match in pattern.finditer(text):
            value = match.group(0).strip()
            if kind == "nom" and len(value) < 4:
                continue
            matches.append({
                "type": kind,
                "label": label,
                "start": match.start(),
                "end": match.end(),
            })

    matches.sort(key=lambda item: (item["start"], item["end"]))
    unique = []
    seen = set()
    for item in matches:
        key = (item["type"], item["start"], item["end"])
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def mask_personal_data(text):
    matches = detect_personal_data(text)
    masked = text
    for item in sorted(matches, key=lambda item: item["start"], reverse=True):
        replacement = f"[{LABELS[item['type']].upper()}]"
        masked = masked[:item["start"]] + replacement + masked[item["end"]:]
    return masked
