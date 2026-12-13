import json
ids = json.load(open("label_sample/ids_for_labelers.json", encoding="utf-8"))
html = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Baku road-surface labeling</title>
<style>
body{font-family:Arial,sans-serif;margin:0;background:#111;color:#eee}
header{padding:10px 16px;background:#1d1d1d;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
main{display:flex;flex-direction:column;align-items:center;padding:12px}
img{max-width:96vw;max-height:70vh;border:2px solid #333;background:#000}
.btns{margin-top:12px;display:flex;gap:10px;flex-wrap:wrap;justify-content:center}
button{padding:12px 18px;font-size:16px;border:0;border-radius:6px;cursor:pointer;color:#fff}
.g{background:#2e7d32}.i{background:#f9a825;color:#111}.p{background:#c62828}.c{background:#555}
.sel{outline:3px solid #fff}
.help{font-size:14px;color:#bbb;max-width:900px;text-align:center;margin-top:10px}
</style></head>
<body>
<header>
 <label>Rater name: <input id="rater" placeholder="your name"></label>
 <span id="prog"></span>
 <button onclick="exportCsv()">Download labels CSV</button>
</header>
<main>
 <div id="pos" style="color:#bbb"></div>
 <img id="img" alt="">
 <div class="btns">
  <button class="g" onclick="setLabel('good')">1 Good</button>
  <button class="i" onclick="setLabel('intermediate')">2 Intermediate</button>
  <button class="p" onclick="setLabel('poor')">3 Poor</button>
  <button class="c" onclick="setLabel('cannot_judge')">0 Cannot judge</button>
 </div>
 <div class="btns">
  <button onclick="move(-1)">&larr; Previous</button>
  <button onclick="move(1)">Next &rarr;</button>
 </div>
 <div class="help">
  Label what the road surface looks like in the picture, not the whole scene.<br>
  <b>Good</b>: smooth asphalt or concrete, no visible damage.
  <b>Intermediate</b>: visible wear, small patches, minor cracks, slight unevenness.
  <b>Poor</b>: large cracks, potholes, broken or heavily patched surface, unpaved or very rough.
  <b>Cannot judge</b>: no road visible, image unreadable, or you cannot tell.<br>
  Keys: 1, 2, 3, 0 to label; arrow keys to move. Progress is saved automatically in this browser.
 </div>
</main>
<script>
const IDS = __IDS__;
let labels = JSON.parse(localStorage.getItem("baku_labels") || "{}");
let i = 0;
function save(){ localStorage.setItem("baku_labels", JSON.stringify(labels)); }
function show(){
  const id = IDS[i];
  document.getElementById("img").src = "label_sample/images/" + id + ".jpg";
  document.getElementById("pos").textContent = "Image " + (i+1) + " of " + IDS.length + " (id " + id + ")";
  document.querySelectorAll(".btns button").forEach(b=>b.classList.remove("sel"));
  const l = labels[id];
  const map = {good:".g", intermediate:".i", poor:".p", cannot_judge:".c"};
  if (l) document.querySelector(map[l]).classList.add("sel");
  const done = Object.keys(labels).filter(k=>IDS.includes(k)).length;
  document.getElementById("prog").textContent = "Labeled: " + done + " / " + IDS.length;
}
function setLabel(v){ labels[IDS[i]] = v; save(); if (i < IDS.length-1) i++; show(); }
function move(d){ i = Math.min(IDS.length-1, Math.max(0, i+d)); show(); }
document.addEventListener("keydown", e=>{
  if (e.target.tagName === "INPUT") return;
  if (e.key==="1") setLabel("good");
  if (e.key==="2") setLabel("intermediate");
  if (e.key==="3") setLabel("poor");
  if (e.key==="0") setLabel("cannot_judge");
  if (e.key==="ArrowRight") move(1);
  if (e.key==="ArrowLeft") move(-1);
});
function exportCsv(){
  const rater = document.getElementById("rater").value.trim() || "unnamed";
  let out = "image_id,rater,label\\n";
  for (const id of IDS) out += id + "," + rater + "," + (labels[id] || "") + "\\n";
  const blob = new Blob([out], {type:"text/csv"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "labels_" + rater.replace(/\\W+/g,"_") + ".csv";
  a.click();
}
show();
</script></body></html>
"""
open("label_sample/label_sample.html", "w", encoding="utf-8").write(html.replace("__IDS__", json.dumps(ids)))
print("ok", len(ids))
