const study = window.study;
const el = id => document.getElementById(id);
const percent = value => (100 * value).toFixed(1) + "%";

function cell(row, value) {
  const item = row.insertCell();
  item.textContent = value;
  return item;
}

function score(row, metric) {
  const item = cell(row, percent(metric.accuracy));
  const bar = document.createElement("span");
  bar.className = "score-bar";
  bar.setAttribute("aria-hidden", "true");
  const fill = document.createElement("i");
  fill.style.width = percent(metric.accuracy);
  bar.append(fill);
  item.append(bar);
}

function showResults() {
  const roundNames = {reviewed_pilot:"37 images",expanded:"106 images"};
  for (const [round, data] of Object.entries(study.rounds)) {
    const overall = data.metrics.filter(r => r.label === "micro");
    const diagram = document.createElement("div");
    diagram.textContent = roundNames[round];
    const bar = document.createElement("div");
    bar.className = "split-bar";
    for (const [label, n] of [["Train", data.splitSizes.train], ["Test", data.splitSizes.test]]) {
      const segment = document.createElement("span");
      segment.style.flexGrow = n;
      segment.style.flexBasis = "0";
      segment.textContent = label + " " + n;
      bar.append(segment);
    }
    diagram.append(bar);
    el("split-diagram").append(diagram);
    const result = name => overall.find(r => r.model === name);
    for (const [id, name] of [["vit","ImageNet ViT"],["clip","CLIP"]]) {
      const row = el("classifier-results").insertRow();
      cell(row, roundNames[round]);
      cell(row, name);
      score(row, result(id + "-linear"));
      score(row, result(id + "-mlp"));
    }
    for (const [id, name] of [["linear","Linear"],["mlp","MLP"]]) {
      const row = el("encoder-results").insertRow();
      cell(row, roundNames[round]);
      cell(row, name);
      score(row, result("vit-" + id));
      score(row, result("clip-" + id));
    }
  }
  el("classifier-conclusion").textContent = "The linear models tied for the best score in the first round, alongside ViT with the small network. In the second round, both linear models scored higher than their small networks.";
  el("encoder-conclusion").textContent = "With the linear classifier, CLIP and ViT tied in the first round. ViT led by one correct answer in the second.";
}

function setupEvidence() {
  const rounds = {reviewed_pilot:"37 images",expanded:"106 images"};
  const models = {"clip-linear":"CLIP + Linear","clip-mlp":"CLIP + MLP",
    "vit-linear":"ImageNet ViT + Linear","vit-mlp":"ImageNet ViT + MLP"};
  const round = el("evidence-round"), model = el("evidence-model"), artwork = el("evidence-image");
  const options = (select, entries) => select.replaceChildren(...entries.map(([key,label]) => new Option(label,key)));
  const addRow = (id, values) => {
    const row = el(id).insertRow();
    for (const value of values) cell(row,value);
  };
  const labelText = {"1":"Yes","0":"No","-1":"Uncertain","-2":"Missing"};
  for (const [name,data] of Object.entries(study.rounds)) {
    for (const r of data.metrics.filter(r => r.label === "micro")) {
      addRow("evidence-overall",[rounds[name],models[r.model],(r.tp+r.tn)+"/"+r.n,percent(r.accuracy)]);
    }
  }
  options(round,Object.entries(rounds));
  options(model,Object.entries(models));
  round.value = "expanded";
  function showImage() {
    el("evidence-image-results").replaceChildren();
    const data = window.evidencePredictions[round.value][artwork.value];
    const predictions = data?.models[model.value] || [];
    const known = predictions.filter(([,truth,prediction]) => truth >= 0 && prediction !== null);
    el("evidence-image-count").textContent = known.length
      ? known.filter(([,truth,prediction]) => truth === prediction).length + "/" + known.length + " scored answers correct"
      : "No scored answers.";
    for (const [label,truth,prediction] of predictions) {
      addRow("evidence-image-results",[label,labelText[truth],labelText[prediction] ?? "N/A",
        prediction === null ? "N/A" : truth < 0 ? "Unscored" : truth === prediction ? "Correct" : "Incorrect"]);
    }
  }
  function update() {
    el("evidence-attributes").replaceChildren();
    for (const r of study.rounds[round.value].metrics) {
      if (r.model !== model.value || r.label === "micro") continue;
      addRow("evidence-attributes",[r.label,r.n ? (r.tp+r.tn)+"/"+r.n : "N/A",r.n && r.test_yes ? r.tp+"/"+r.test_yes : "N/A",r.note || ""]);
    }
    const previous = artwork.value;
    const artworks = Object.entries(window.evidencePredictions[round.value]);
    options(artwork,artworks.map(([id,data])=>[id,data.title+" · "+id]));
    if (artworks.some(([id])=>id===previous)) artwork.value = previous;
    showImage();
  }
  model.onchange = round.onchange = update;
  artwork.onchange = showImage;
  update();
}

if (study) {
  showResults();
  if (window.evidencePredictions) {
    const drawer = document.querySelector(".evidence-drawer");
    drawer.addEventListener("toggle", () => { if (drawer.open) setupEvidence(); }, {once:true});
  }
}
else {
  el("status").hidden = false;
  el("status").textContent = "The recorded experiment data could not be loaded.";
}
