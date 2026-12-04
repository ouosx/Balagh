const $ = id => document.getElementById(id);
const form = $('report-form'), input = $('report'), panel = document.querySelector('.result');
const HISTORY_KEY = 'balagh-history';
const THEME_KEY = 'balagh-theme';
const FALLBACK_EXAMPLES = [
  {id:'retard', title:'Retard', report_text:"Ce matin, un élève est arrivé en retard de quinze minutes en cours de mathématiques, sans autre incident."},
  {id:'insulte', title:'Insulte', report_text:"Pendant la récréation, un élève a insulté un camarade devant plusieurs témoins."},
  {id:'violence', title:'Violence', report_text:"Dans le couloir après le cours, un élève a frappé un camarade et l'a fait tomber."},
  {id:'hors_incident', title:'Hors incident', report_text:"L'élève a beaucoup participé au cours aujourd'hui."},
];
const NEXT_STEPS = {
  mineur: [
    'Noter les faits et le contexte dans le registre habituel.',
    'Prévoir un rappel oral des règles de vie scolaire.',
    'Vérifier dans le règlement les mesures prévues pour un manquement mineur.',
  ],
  modere: [
    'Recueillir les témoignages utiles et informer l’équipe pédagogique concernée.',
    'Prévoir un entretien avec l’élève, et les responsables légaux si la procédure le prévoit.',
    'Consulter le règlement pour les sanctions ou mesures éducatives de niveau intermédiaire.',
  ],
  grave: [
    'Assurer d’abord la sécurité des personnes et signaler selon le protocole de l’établissement.',
    'Documenter les faits sans délai et alerter la direction.',
    'S’appuyer sur le règlement et, si besoin, sur les procédures de protection en vigueur.',
  ],
  a_verifier: [
    'Compléter le récit : lieu, moment, témoins, conséquences.',
    'Ne pas conclure avant une vérification humaine.',
    'Relire le règlement uniquement une fois les faits clarifiés.',
  ],
  hors_incident: [
    'Ce texte ne décrit pas un incident disciplinaire à traiter.',
    'Conserver le récit seulement s’il sert à un autre suivi pédagogique.',
    'Rédiger un nouveau signalement si des faits disciplinaires doivent être orientés.',
  ],
};
let lastResult = null;
let lastCategory = null;
let privacyCheckPending = false;

function loadHistory() {
  try {
    const items = JSON.parse(localStorage.getItem(HISTORY_KEY) || '[]');
    return Array.isArray(items) ? items : [];
  } catch {
    return [];
  }
}

function saveHistoryEntry(entry) {
  const items = [entry, ...loadHistory().filter(item => item.text !== entry.text)].slice(0, 8);
  localStorage.setItem(HISTORY_KEY, JSON.stringify(items));
  renderHistory();
}

function renderHistory() {
  const items = loadHistory();
  const list = $('history-list');
  list.replaceChildren();
  if (!items.length) {
    const empty = document.createElement('li');
    empty.className = 'history-empty';
    empty.textContent = 'Aucune analyse récente.';
    list.append(empty);
    return;
  }
  for (const item of items) {
    const li = document.createElement('li');
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'history-item';
    const when = new Date(item.ts).toLocaleString('fr-FR', {dateStyle:'short', timeStyle:'short'});
    const strong = document.createElement('strong');
    strong.textContent = item.label;
    const time = document.createElement('span');
    time.textContent = when;
    const preview = document.createElement('em');
    preview.textContent = item.preview;
    button.append(strong, time, preview);
    button.addEventListener('click', () => {
      input.value = item.text;
      input.dispatchEvent(new Event('input'));
      input.focus();
    });
    li.append(button);
    list.append(li);
  }
}

function renderNextSteps(category) {
  const list = $('next-steps');
  list.replaceChildren();
  const steps = NEXT_STEPS[category] || NEXT_STEPS.a_verifier;
  for (const step of steps) {
    const li = document.createElement('li');
    li.textContent = step;
    list.append(li);
  }
}

function renderExamples(examples) {
  const box = $('examples');
  box.replaceChildren();
  for (const example of examples) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'example-chip';
    button.textContent = example.title;
    button.addEventListener('click', () => {
      input.value = example.report_text;
      input.dispatchEvent(new Event('input'));
      input.focus();
    });
    box.append(button);
  }
}

async function loadExamples() {
  try {
    const response = await fetch('/api/examples');
    const data = await response.json();
    if (response.ok && Array.isArray(data.examples) && data.examples.length) {
      renderExamples(data.examples);
      return;
    }
  } catch { /* repli local */ }
  renderExamples(FALLBACK_EXAMPLES);
}

function applyTheme(theme) {
  const dark = theme === 'dark';
  document.documentElement.dataset.theme = dark ? 'dark' : 'light';
  $('theme-toggle').setAttribute('aria-pressed', String(dark));
  $('theme-toggle').textContent = dark ? 'Clair' : 'Sombre';
  $('theme-toggle').setAttribute('aria-label', dark ? 'Activer le thème clair' : 'Activer le thème sombre');
  localStorage.setItem(THEME_KEY, dark ? 'dark' : 'light');
}

function resetResult() {
  lastResult = null;
  lastCategory = null;
  $('analysis').hidden = true; $('error').hidden = true; $('empty').hidden = false;
  $('status').textContent = 'En attente'; $('status').className = 'status';
  $('copy-status').textContent = '';
}

input.addEventListener('input', () => {
  $('counter').textContent = `${input.value.length.toLocaleString('fr-FR')} / 10 000 caractères`;
  $('privacy-warning').hidden = true;
  privacyCheckPending = false;
  resetResult();
});
input.addEventListener('keydown', event => {
  if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
    event.preventDefault();
    form.requestSubmit();
  }
});
$('clear').addEventListener('click', () => {
  input.value = ''; $('privacy-warning').hidden = true; privacyCheckPending = false;
  input.dispatchEvent(new Event('input')); input.focus();
});
async function analyzeReport(reportText) {
  resetResult();
  panel.setAttribute('aria-busy', 'true');
  $('analyze').disabled = $('clear').disabled = input.disabled = true;
  $('button-text').textContent = 'Analyse en cours…'; $('status').textContent = 'En cours…';
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 180000);
  try {
    const response = await fetch('/api/analyze-report', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({report_text:reportText}), signal:controller.signal});
    let data;
    try { data = await response.json(); } catch { throw new Error('Le serveur a renvoyé une réponse illisible. Réessayez dans un instant.'); }
    if (!response.ok) throw new Error(data.error || 'L’analyse est momentanément indisponible.');
    const details = data.details, level = data.disciplinary_level;
    const label = ({mineur:'Mineur', modere:'Modéré', grave:'Grave',
      a_verifier:'À vérifier', hors_incident:'Hors incident'})[data.category]
      || ({1:'Mineur', 2:'Modéré', 3:'Grave'})[level] || 'À vérifier';
    lastCategory = data.category;
    $('level').textContent = label; $('level-number').textContent = level ? `0${level}` : '—';
    $('level-card').dataset.level = level ?? data.category ?? 'unknown';
    $('model-label').textContent = ({
      tfidf_logistic_regression:'NIVEAU INDICATIF · MODÈLE TF-IDF',
      rules_fallback:'NIVEAU INDICATIF · RÈGLES DE SECOURS',
      urgent_safety_rule:'NIVEAU INDICATIF · VÉRIFICATION URGENTE',
      context_abstention:'NIVEAU INDICATIF · CONTEXTE À VÉRIFIER',
    })[details.method] || 'NIVEAU INDICATIF';
    $('reason').textContent = details.severity_confidence == null
      ? details.reason
      : `${details.reason} Confiance indicative du classifieur : ${Math.round(details.severity_confidence*100)} %.`;
    $('keywords').replaceChildren();
    const words = [...new Set((details.matched_keywords || []).map(item => item.keyword))];
    for (const word of words) { const chip = document.createElement('span'); chip.className = 'chip'; chip.textContent = word; $('keywords').append(chip); }
    if (!words.length) $('keywords').textContent = 'Aucun mot-clé affirmé retenu.';
    const contextual = [...new Set((details.contextual_mentions || []).map(item => item.keyword))];
    $('context').hidden = !contextual.length;
    $('context').textContent = `Mentions à interpréter dans leur contexte : ${contextual.join(', ')}.`;
    const sentiment = ({1:'Très négatif',2:'Négatif',3:'Neutre',4:'Positif',5:'Très positif'})[details.stars];
    $('sentiment').textContent = sentiment
      ? `${sentiment} (${details.stars}/5) · Score du modèle de sentiment : ${details.confidence == null ? 'indisponible' : Math.round(details.confidence*100)+' %'}. Ce score n’intervient pas dans le niveau.`
      : 'Analyse de sentiment indisponible; elle ne sert pas au calcul du niveau.';
    renderNextSteps(data.category);
    lastResult = `Balagh — Analyse indicative\nNiveau : ${label}\n${details.reason}\nPistes : ${(NEXT_STEPS[data.category] || []).join(' ')}\nMots-clés : ${words.join(', ') || 'aucun'}\nÀ confirmer par une personne.`;
    saveHistoryEntry({
      ts: Date.now(),
      label,
      preview: reportText.length > 90 ? `${reportText.slice(0, 90)}…` : reportText,
      text: reportText,
    });
    $('empty').hidden = true; $('analysis').hidden = false;
    $('status').textContent = 'Analyse terminée'; $('status').className = 'status done';
  } catch (error) {
    $('empty').hidden = true; $('error').hidden = false;
    $('error').textContent = error.name === 'AbortError' ? 'Le délai d’analyse est dépassé. Réessayez dans un instant.' : error.message;
    $('status').textContent = 'À réessayer';
  } finally {
    clearTimeout(timeout); panel.setAttribute('aria-busy','false');
    $('analyze').disabled = $('clear').disabled = input.disabled = false;
    $('button-text').textContent = 'Analyser le signalement';
  }
}
form.addEventListener('submit', async event => {
  event.preventDefault();
  if (!input.value.trim()) { input.setCustomValidity('Décrivez la situation avant de lancer l’analyse.'); input.reportValidity(); input.setCustomValidity(''); return; }
  if (privacyCheckPending) return;

  const reportText = input.value.trim();
  privacyCheckPending = true;
  try {
    const response = await fetch('/api/detect-personal-data', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({report_text: reportText})
    });
    let data;
    try { data = await response.json(); }
    catch { throw new Error('Impossible de vérifier les données personnelles.'); }
    if (!response.ok) throw new Error(data.error || 'Impossible de vérifier les données personnelles.');
    if (data.detected) {
      const counts = {};
      for (const match of data.matches) counts[match.label] = (counts[match.label] || 0) + 1;
      const summary = Object.entries(counts).map(([label, count]) => `${count} ${label.toLowerCase()}${count > 1 ? 's' : ''}`).join(', ');
      $('privacy-details').textContent = `Détection heuristique : ${summary}. Vérifiez également les données qui pourraient ne pas avoir été reconnues.`;
      $('masked-preview').value = data.masked_text;
      $('privacy-warning').hidden = false;
      $('privacy-warning').scrollIntoView({behavior: 'smooth', block: 'nearest'});
      return;
    }
    privacyCheckPending = false;
    await analyzeReport(reportText);
  } catch (error) {
    privacyCheckPending = false;
    $('error').hidden = false;
    $('error').textContent = error.message;
  }
});
$('use-masked').addEventListener('click', () => {
  input.value = $('masked-preview').value;
  input.dispatchEvent(new Event('input'));
  $('privacy-warning').hidden = true;
  privacyCheckPending = false;
  analyzeReport(input.value.trim());
});
$('continue-with-data').addEventListener('click', () => {
  $('privacy-warning').hidden = true;
  privacyCheckPending = false;
  analyzeReport(input.value.trim());
});
$('cancel-privacy').addEventListener('click', () => {
  $('privacy-warning').hidden = true;
  privacyCheckPending = false;
  input.focus();
});
$('copy').addEventListener('click', async () => {
  if (!lastResult) return;
  try { await navigator.clipboard.writeText(lastResult); $('copy-status').textContent = 'Résultat copié.'; }
  catch { $('copy-status').textContent = 'Copie indisponible. Sélectionnez le résultat manuellement.'; }
});
$('print-result').addEventListener('click', () => window.print());
$('clear-history').addEventListener('click', () => {
  localStorage.removeItem(HISTORY_KEY);
  renderHistory();
});
$('theme-toggle').addEventListener('click', () => {
  applyTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');
});

applyTheme(localStorage.getItem(THEME_KEY) === 'dark' ? 'dark' : 'light');
renderHistory();
loadExamples();
