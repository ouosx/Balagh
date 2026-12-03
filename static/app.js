const $ = id => document.getElementById(id);
const form = $('report-form'), input = $('report'), panel = document.querySelector('.result');
let lastResult = null;
let privacyCheckPending = false;
function resetResult() {
  lastResult = null;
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
    lastResult = `Balagh — Analyse indicative\nNiveau : ${label}\n${details.reason}\nMots-clés : ${words.join(', ') || 'aucun'}\nÀ confirmer par une personne.`;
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
