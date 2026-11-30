"""Triage assisté: classifieur TF-IDF, secours par règles et sentiment informatif."""
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

SENTIMENT_MODEL_ID = "nlptown/bert-base-multilingual-uncased-sentiment"
SEVERITY_MODEL_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "tfidf_logreg_scolaire_5000_deployed.joblib"
SEVERITY_MODEL_ID = "tfidf-logistic-regression-school-gridsearch-5000"
SEVERITY_CONFIDENCE_THRESHOLD = 0.40
MAX_LENGTH = 512
KEYWORDS = {
    3: ("violence", "violent", "violente", "frapper", "frappe", "frappé", "bagarre",
        "blessure", "blessé", "arme", "agression", "agresser", "agressé",
        "menace grave", "coup", "coups", "battre", "battu", "tuer", "attaque"),
    2: ("insulte", "insulté", "insulter", "triché", "triche", "tricherie",
        "refus", "refuse", "refusé", "refuser", "menace", "menacer",
        "irrespectueux", "insolence", "insolent", "crié", "crie", "crier"),
    1: ("retard", "bavardage", "bavard", "bavarder", "distrait", "oubli", "oublié"),
}
LABELS = {1: "mineur", 2: "modere", 3: "grave", None: "a_verifier"}
CATEGORY_LEVELS = {"mineur": 1, "modere": 2, "grave": 3,
                   "a_verifier": None, "hors_incident": None}
# Règles locales : ce n'est pas un analyseur grammatical complet.
CLAUSE_BREAK = re.compile(
    r"[.!?;\n]|\b(?:mais|cependant|pourtant|puis)\b|"
    r"\b(?:et|alors que)\s+(?=(?:il|elle|ils|elles|un|une|le|la|les|l['’])\b)"
)
NEGATION = re.compile(r"\b(?:pas|jamais|aucun(?:e|s|es)?|sans|ni|non)\b")
ACCIDENT = re.compile(r"\b(?:accident\w*|involontaire\w*)\b")
EDUCATIONAL = re.compile(
    r"\b(?:scene de theatre|dans (?:un|le|ce) roman|"
    r"(?:etudie|etudient|lu|lit|lire) (?:un|le|ce) texte|citation litteraire)\b"
)
URGENT_ABSTENTION = [
    (re.compile(r"\b(?:couteau|arme|lame)\b"), "Arme potentielle mentionnée : vérification immédiate par un adulte responsable."),
    (re.compile(r"\b(?:se faire du mal|automutil\w*|suicid\w*|ne (?:veux|veut|voulait) plus vivre)\b"), "Propos de détresse ou d'automutilation : relais humain de protection requis."),
    (re.compile(r"\b(?:inconscient\w*|ne repond plus|perte de connaissance)\b"), "Urgence médicale potentielle : faire intervenir un adulte et les secours selon le protocole local."),
    (re.compile(r"\b(?:disparu\w*|introuvable)\b"), "Personne potentiellement introuvable : vérification immédiate de sa sécurité."),
    (re.compile(r"\b(?:maltrait\w*|violence a la maison|frappe a la maison)\b"), "Possible maltraitance : appliquer le protocole de protection compétent."),
    (re.compile(r"\b(?:fils nus|incendie|flammes|fumee|liquide inconnu)\b"), "Danger matériel ou environnemental potentiel : mise en sécurité et vérification humaine."),
]


def mention_context(segment, start, end):
    """Retourner un motif local, sans traiter une citation comme automatiquement fausse."""
    before = segment[:start]
    after = segment[end:]
    prefix = ' '.join(re.findall(r"[a-z]+", before)[-6:])
    # « pas seulement frappé » affirme bien l'action.
    scoped = re.sub(r"\bpas (?:seulement|uniquement)\b", '', prefix)
    scoped = re.sub(r"\bsans (?:raison|hesitation|avertissement|provocation)\b", '', scoped)
    if NEGATION.search(scoped):
        return 'negation'
    # Négation après le nom : « la violence n'est pas confirmée ».
    if re.match(r"\s+n['’]?(?:est|etait|a)\s+(?:pas|jamais)\b", after):
        return 'negation'
    if ACCIDENT.search(segment):
        return 'contexte_accidentel'
    if EDUCATIONAL.search(segment):
        return 'contexte_pedagogique'
    return None


class ModelUnavailableError(RuntimeError):
    pass


def validate_text(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("report_text doit être une chaîne non vide.")
    if len(text) > 10000:
        raise ValueError("Le signalement dépasse 10 000 caractères.")
    return text.strip()


@lru_cache(maxsize=1)
def load_classifier():
    try:
        import torch
        from transformers import pipeline
        return pipeline("sentiment-analysis", model=SENTIMENT_MODEL_ID,
                        device=0 if torch.cuda.is_available() else -1)
    except Exception as exc:
        raise ModelUnavailableError("Impossible de charger le modèle de sentiment informatif. Vérifiez sa disponibilité locale ou la connexion au premier téléchargement.") from exc


@lru_cache(maxsize=1)
def load_severity_model():
    try:
        import joblib
        bundle = joblib.load(SEVERITY_MODEL_PATH)
        accepted_artifact_types = {
            "prototype_ai_annotated_synthetic",
            "grid_search_candidate_ai_annotated_synthetic_5000",
        }
        if bundle.get("artifact_type") not in accepted_artifact_types:
            raise ValueError("Le fichier n'est pas un modèle prototype Balagh reconnu.")
        model = bundle["pipeline"]
        expected = {"mineur", "modere", "grave", "a_verifier", "hors_incident"}
        if set(model.classes_) != expected:
            raise ValueError("Les classes du modèle Balagh sont incomplètes.")
        return model
    except Exception as exc:
        raise ModelUnavailableError("Le modèle de gravité expérimental est indisponible.") from exc


def normalize(text):
    return ''.join(c for c in unicodedata.normalize('NFD', text.casefold())
                   if unicodedata.category(c) != 'Mn')


def assess_keywords(text):
    matches = []
    ignored = []
    for segment in CLAUSE_BREAK.split(normalize(text)):
        seen = set()
        for level, words in KEYWORDS.items():
            for word in words:
                for match in re.finditer(r"\b" + re.escape(normalize(word)) + r"\b", segment):
                    key = (match.start(), match.end(), level)
                    if key in seen:
                        continue
                    seen.add(key)
                    item = {"keyword": word, "level": level}
                    context = mention_context(segment, match.start(), match.end())
                    if context:
                        item['context_reason'] = context
                        ignored.append(item)
                    else:
                        matches.append(item)
    level = max((item['level'] for item in matches), default=None)
    # Une négation explicite ne rend pas ambigu un autre incident affirmé.
    # Les accidents et contextes pédagogiques restent soumis à vérification.
    ambiguous = [item for item in ignored if item['context_reason'] != 'negation']
    if ambiguous and max(item['level'] for item in ambiguous) > (level or 0):
        level = None
    return level, matches, ignored


def detect_urgent_abstention(text):
    """Flag selected safeguarding hazards; negated mentions do not trigger it."""
    normalized = normalize(text)
    for pattern, reason in URGENT_ABSTENTION:
        for match in pattern.finditer(normalized):
            if mention_context(normalized, match.start(), match.end()) == "negation":
                continue
            return reason
    return None


def classify_report_fr(text: str) -> dict:
    text = validate_text(text)
    rule_level, matches, ignored = assess_keywords(text)
    urgent_reason = detect_urgent_abstention(text)
    stars = None
    sentiment_confidence = None
    try:
        sentiment_classifier = load_classifier()
        if len(sentiment_classifier.tokenizer(text, truncation=False)["input_ids"]) <= MAX_LENGTH:
            sentiment_result = sentiment_classifier(text, truncation=False)[0]
            stars = int(sentiment_result['label'].split()[0])
            sentiment_confidence = round(float(sentiment_result['score']), 4)
    except Exception:
        # Sentiment is optional information and must never block severity triage.
        pass

    category = None
    level = None
    severity_confidence = None
    method = "rules_fallback"
    reason = None
    if urgent_reason:
        category = "a_verifier"
        reason = urgent_reason
        method = "urgent_safety_rule"
    elif ignored and not matches:
        if all(item.get("context_reason") == "negation" for item in ignored):
            category = "hors_incident"
            reason = "Le comportement évoqué paraît explicitement nié; vérification recommandée."
        else:
            category = "a_verifier"
            reason = "Mention hors contexte direct ou ambiguë; vérification humaine nécessaire."
        method = "context_abstention"
    else:
        try:
            severity_model = load_severity_model()
            probabilities = severity_model.predict_proba([text])[0]
            best_index = int(probabilities.argmax())
            predicted_category = str(severity_model.classes_[best_index])
            severity_confidence = round(float(probabilities[best_index]), 4)
            if severity_confidence >= SEVERITY_CONFIDENCE_THRESHOLD:
                category = predicted_category
                level = CATEGORY_LEVELS[category]
                reason = ("Suggestion issue du classifieur TF-IDF; à confirmer par une personne."
                          if level is not None else
                          "Le modèle recommande une vérification humaine avant toute décision.")
                method = "tfidf_logistic_regression"
        except ModelUnavailableError:
            pass

        if category is None:
            if rule_level is not None:
                level = rule_level
                category = LABELS[level]
                reason = "Repli sur les règles locales; résultat indicatif à vérifier."
            else:
                category = "a_verifier"
                reason = "Confiance insuffisante ou aucun indice fiable; vérification humaine nécessaire."
            method = "rules_fallback"

    level = CATEGORY_LEVELS[category]
    return {
        "level": level, "label": category, "stars": stars,
        "confidence": sentiment_confidence, "confidence_scope": "sentiment",
        "severity_confidence": severity_confidence,
        "method": method,
        "severe_keyword": next((m['keyword'] for m in matches if m['level'] == 3), None),
        "matched_keywords": matches, "contextual_mentions": ignored,
        "reason": reason, "requires_review": True,
        # The primary model is the severity classifier; sentiment stays separate.
        "model": SEVERITY_MODEL_ID, "severity_model": SEVERITY_MODEL_ID,
        "sentiment_model": SENTIMENT_MODEL_ID,
    }
