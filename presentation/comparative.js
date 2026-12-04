const study = window.study;
const el = id => document.getElementById(id);
const percent = value => Number.isFinite(value) ? (100 * value).toFixed(1) + "%" : "N/A";
const measures = {
  accuracy:["Accuracy","How many predictions were correct?"],
  precision:["Precision","How many predicted Yes labels were correct?"],
  recall:["Recall","How many actual Yes labels were found?"],
  f1:["F1-score","How well did the model balance precision and recall?"]
};
const measureValues = row => Object.keys(measures).map(key=>percent(row[key]));
const conclusions = {
  classifier:{
    accuracy:"Adding the hidden layer did not increase the number correct in any of the four comparisons. It tied once and lost one to three correct answers in the others.",
    precision:"Precision rose only with ViT in the 106-image round, from 74.1% to 75.0%. The network made fewer incorrect Yes predictions, and also fewer correct Yes predictions.",
    recall:"Recall rose only with ViT in the pilot: the network found 6 of 12 human Yes labels, compared with 5 for the linear head. Recall fell in the other three comparisons.",
    f1:"F1 rose only with ViT in the pilot, from 52.6% to 57.1%. It fell in the other three comparisons."
  },
  encoder:{
    accuracy:"Changing image features made a difference of at most one correct answer per comparison. ViT led twice and tied twice.",
    precision:"Both feature sets tied in the pilot. With 106 images, ViT had higher precision with either classifier, so its Yes predictions agreed with the human labels more often.",
    recall:"ViT found more Yes labels with the small network in the pilot. With 106 images, CLIP found more with either classifier: 22 vs. 20 with the linear head and 20 vs. 15 with the small network.",
    f1:"ViT had higher F1 with the small network in the pilot; the linear heads tied. With 106 images, CLIP had higher F1 with either classifier."
  }
};

function cell(row, value) {
  const item = row.insertCell();
  item.textContent = value;
  return item;
}

function score(row, value) {
  const item = cell(row, percent(value));
  if (!Number.isFinite(value)) return;
  const bar = document.createElement("span");
  bar.className = "score-bar";
  bar.setAttribute("aria-hidden", "true");
  const fill = document.createElement("i");
  fill.style.width = percent(value);
  bar.append(fill);
  item.append(bar);
}

function showResults() {
  const roundNames = {reviewed_pilot:"37 images",expanded:"106 images"};
  const charts = {
    classifier:[["CLIP","clip-linear","clip-mlp"],["ImageNet ViT","vit-linear","vit-mlp"]],
    encoder:[["Linear","clip-linear","vit-linear"],["Small neural network","clip-mlp","vit-mlp"]]
  };
  for (const [chart, comparisons] of Object.entries(charts)) {
    const select = el(chart+"-metric");
    select.replaceChildren(...Object.entries(measures).map(([key,[name]])=>new Option(name,key)));
    function render() {
      const metric = select.value;
      el(chart+"-explanation").textContent = measures[metric].join(" · ");
      el(chart+"-conclusion").textContent = conclusions[chart][metric];
      const table = el(chart+"-results");
      table.replaceChildren();
      for (const [round, data] of Object.entries(study.rounds)) {
        const overall = data.metrics.filter(r=>r.label==="micro");
        const result = name => overall.find(r=>r.model===name)[metric];
        for (const [label,left,right] of comparisons) {
          const row = table.insertRow();
          cell(row,roundNames[round]);
          cell(row,label);
          score(row,result(left));
          score(row,result(right));
        }
      }
    }
    select.onchange = render;
    render();
  }
  for (const [round, data] of Object.entries(study.rounds)) {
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
  }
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
      addRow("evidence-overall",[rounds[name],models[r.model],(r.tp+r.tn)+"/"+r.n,...measureValues(r)]);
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
      addRow("evidence-attributes",[r.label,r.n ? (r.tp+r.tn)+"/"+r.n : "N/A",...measureValues(r),r.note || ""]);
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

function showAnnotationCounts() {
  const target = el("annotation-counts");
  for (const [round, rows] of Object.entries(window.annotationCounts || {})) {
    const table = document.createElement("table");
    const caption = table.createCaption();
    caption.textContent = round;
    const header = table.createTHead().insertRow();
    for (const label of ["Category","All Yes / No / Uncertain","Test Yes / No / Uncertain"]) {
      const th = document.createElement("th");
      th.scope = "col";
      th.textContent = label;
      header.append(th);
    }
    const body = table.createTBody();
    for (const values of rows) {
      const row = body.insertRow();
      for (const value of values) cell(row,value);
    }
    const scroll = document.createElement("div");
    scroll.className = "scroll";
    scroll.append(table);
    target.append(scroll);
  }
}

if (study) {
  showResults();
  showAnnotationCounts();
  if (window.evidencePredictions) {
    const drawer = el("model-evidence");
    drawer.addEventListener("toggle", () => { if (drawer.open) setupEvidence(); }, {once:true});
  }
}
else {
  el("status").hidden = false;
  el("status").textContent = "The recorded experiment data could not be loaded.";
}
