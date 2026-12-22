"use strict";

const byId = id => document.getElementById(id);
const fileInput = byId("csv");
const dropZone = byId("drop-zone");
const uploadButton = byId("upload-button");
const sampleButton = byId("sample-button");
const trainButton = byId("train");
const benchmarkButton = byId("compare");
const contamination = byId("contamination");
const modelSelect = byId("model");
const formatCount = new Intl.NumberFormat().format;
const formatPercent = new Intl.NumberFormat(undefined, { style: "percent", maximumFractionDigits: 1 }).format;
let selectedFile;
let dataset;
let sampleAvailable = false;
let busy = false;
let scanning = false;

function status(id, message, error = false) {
  const element = byId(id);
  element.textContent = message;
  element.classList.toggle("error", error);
}

function updateControls() {
  fileInput.disabled = busy;
  uploadButton.disabled = busy || !selectedFile;
  sampleButton.disabled = busy || !sampleAvailable;
  trainButton.disabled = busy || !dataset;
  contamination.disabled = busy;
  modelSelect.disabled = busy;
}

function isSupervised(modelType) {
  return modelType === "random_forest" || modelType === "gradient_boosting";
}

function showModelControls() {
  const svm = modelSelect.value === "one_class_svm";
  const supervised = isSupervised(modelSelect.value);
  const label = byId("parameter-label");
  label.textContent = svm ? "Nu (%)" : "Expected anomalies (%)";
  label.hidden = supervised;
  contamination.hidden = supervised;
  const help = byId("model-help");
  if (supervised) {
    help.textContent = "Learns from up to 20,000 labeled normal and attack rows. Try this if you have examples of both.";
  } else if (svm) {
    help.textContent = "Learns from up to 5,000 normal rows. Nu controls how much normal training traffic can fall outside its boundary.";
  } else {
    help.textContent = "Isolation Forest flags unusual flows. Keep 5% for a first run, then compare missed attacks and false alarms.";
  }
}

async function request(path, options) {
  const response = await fetch(path, options);
  const payload = await response.json().catch(() => null);
  if (!response.ok || !payload) {
    const detail = payload?.detail;
    const message = Array.isArray(detail) ? detail.map(error => error.msg).join(" ") : detail;
    throw new Error(message || `Request failed (HTTP ${response.status}).`);
  }
  return payload;
}

function chooseFile(file) {
  selectedFile = file;
  byId("file-name").textContent = file?.name ?? "Choose a CSV or Wireshark capture";
  byId("evaluation-capture-tools").hidden = !captureFile(file);
  byId("evaluation-labels").value = "";
  updateControls();
}

function captureFile(file) {
  return !!file && /\.(pcap|pcapng|cap)$/i.test(file.name);
}

async function downloadConverted(file, statusId) {
  if (!file) return;
  status(statusId, "Extracting flows from the capture…");
  try {
    const body = new FormData();
    body.append("file", file);
    const response = await fetch("/api/capture/convert", { method: "POST", body });
    if (!response.ok) {
      const data = await response.json();
      throw new Error(data.detail || "Capture conversion failed.");
    }
    const url = URL.createObjectURL(await response.blob());
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "traffic-flows.csv";
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    status(statusId, "Extracted flows downloaded. Use first_packet to match each flow to its label.");
  } catch (error) {
    status(statusId, error.message, true);
  }
}
byId("evaluation-convert").addEventListener("click", () => downloadConverted(selectedFile, "upload-status"));

function showDataset(info) {
  dataset = info;
  byId("total").textContent = formatCount(info.records);
  byId("normal").textContent = formatCount(info.normal);
  byId("attacks").textContent = formatCount(info.anomalies);
  byId("dataset-name").textContent = info.filename;
  const officialTest = info.filename?.toLowerCase() === "unsw_nb15_testing-set.csv";
  status("upload-status", officialTest
    ? `${formatCount(info.records)} rows loaded. This workflow trains on part of the file. Use Model benchmark to keep this file for testing only.`
    : `${formatCount(info.records)} records loaded. Choose a model to continue.`);
  status("train-status", "Ready to train.");
}

function clearEvaluation() {
  byId("results-empty").hidden = false;
  byId("view-results").hidden = true;
  byId("results").hidden = true;
  byId("evaluation-insight").hidden = true;
  byId("flagged-table").hidden = true;
  byId("alert-review").hidden = true;
  byId("alert-count").textContent = "—";
  byId("alert-context").textContent = "After evaluation";
  status("flagged-status", "Run an evaluation to inspect alerts.");
}

async function loadDataset(path, body) {
  busy = true;
  updateControls();
  status("upload-status", "Loading dataset…");
  try {
    const { dataset_info: info } = await request(path, { method: "POST", body });
    clearEvaluation();
    showDataset(info);
    fileInput.value = "";
    chooseFile();
  } catch (error) {
    status("upload-status", error.message, true);
  } finally {
    busy = false;
    updateControls();
  }
}

function showMetrics(metrics) {
  for (const key of ["precision", "recall", "f1_score"]) {
    byId(key).textContent = metrics[key].toFixed(3);
  }
  const [[tn, fp], [fn, tp]] = metrics.confusion_matrix;
  for (const [id, count] of Object.entries({ tn, fp, fn, tp })) {
    byId(id).textContent = formatCount(count);
  }
  byId("results").hidden = false;
  byId("results-empty").hidden = true;
  byId("view-results").hidden = false;
  const tested = tn + fp + fn + tp;
  const missed = formatCount(fn);
  const falseAlarms = formatCount(fp);
  byId("holdout-summary").textContent =
    `${metrics.model_name} evaluated ${formatCount(tested)} held-out rows and detected ${formatCount(tp)} of ${formatCount(tp + fn)} labeled attacks.`;
  byId("missed-summary").textContent =
    `${missed} of ${formatCount(tp + fn)} labeled attack rows`;
  byId("missed-next").textContent = fn
    ? `The model passed ${formatPercent(fn / (tp + fn))} of labeled attacks as normal. Compare recall with another model on the same split before relying on it.`
    : "Every labeled attack in this split was flagged. Repeat on a separate dataset to see whether that holds.";
  byId("false-summary").textContent =
    `${falseAlarms} of ${formatCount(tn + fp)} labeled normal rows`;
  byId("false-next").textContent = fp
    ? `${formatPercent(fp / (tn + fp))} of normal rows became alerts. Check flagged flows against normal traffic and logs before acting.`
    : "No normal rows were flagged in this split. Check a separate dataset before estimating how many alerts you’ll need to review.";
  byId("evaluation-insight").hidden = false;
  status("train-status", `${metrics.model_name} evaluation complete.`);
}

function fillCells(row, values) {
  for (const value of values) {
    row.insertCell().textContent = value == null ? "—" :
      typeof value === "number" ? formatCount(value) : value;
  }
}

function reviewAlert(alert) {
  const title = byId("review-title");
  title.textContent = `Review data row ${formatCount(alert.data_row)}`;
  byId("review-finding").textContent = alert.actual === "Anomaly"
    ? "The model flagged this row, and the dataset labels it as an attack. Use the original row to examine the traffic details."
    : "The model flagged this row, but the dataset labels it normal. Compare it with similar legitimate traffic to understand the false alarm.";
  byId("alert-review").hidden = false;
  title.focus();
}

async function showAlerts(modelType) {
  status("flagged-status", "Loading alerts…");
  try {
    const data = await request("/api/predict", { method: "POST" });
    const rows = byId("flagged-rows");
    rows.replaceChildren();
    const supervised = isSupervised(modelType);
    byId("alert-score-heading").textContent = supervised ? "Attack probability" : "Anomaly score";
    for (const alert of data.top_anomalies) {
      const row = rows.insertRow();
      const {proto, spkts, sbytes} = alert.traffic;
      const score = supervised ? `${(-100 * alert.anomaly_score).toFixed(1)}%` : alert.anomaly_score.toFixed(4);
      const review = document.createElement("button");
      review.type = "button";
      review.className = "row-link";
      review.textContent = formatCount(alert.data_row);
      review.setAttribute("aria-label", `Review data row ${formatCount(alert.data_row)}`);
      review.addEventListener("click", () => reviewAlert(alert));
      row.insertCell().append(review);
      fillCells(row, [proto, spkts, sbytes, score]);
      row.lastElementChild.classList.add("score");
      const badge = document.createElement("span");
      const isAttack = alert.actual === "Anomaly";
      badge.className = isAttack ? "outcome" : "outcome false-positive";
      badge.textContent = isAttack ? "Attack caught" : "False positive";
      row.insertCell().append(badge);
    }
    byId("alert-count").textContent = formatCount(data.anomalies_detected);
    byId("alert-context").textContent = `${data.anomaly_percentage.toFixed(1)}% of holdout rows`;
    byId("flagged-table").hidden = data.top_anomalies.length === 0;
    const ranking = supervised ? "Highest predicted attack probabilities first." : "Lower scores indicate more unusual traffic.";
    status("flagged-status", data.anomalies_detected
      ? `Showing ${data.top_anomalies.length} of ${formatCount(data.anomalies_detected)} alerts. ${ranking} Select a row number to review it.`
      : "The model flagged no traffic in the holdout.");
  } catch (error) {
    status("flagged-status", error.message, true);
  }
}

fileInput.addEventListener("change", () => chooseFile(fileInput.files[0]));
dropZone.addEventListener("dragover", event => {
  event.preventDefault();
  if (!busy) dropZone.classList.add("dragging");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragging"));
dropZone.addEventListener("drop", event => {
  event.preventDefault();
  dropZone.classList.remove("dragging");
  if (!busy && event.dataTransfer.files.length) chooseFile(event.dataTransfer.files[0]);
});
byId("upload").addEventListener("submit", event => {
  event.preventDefault();
  if (busy || !selectedFile) return;
  const body = new FormData();
  body.append("file", selectedFile);
  if (byId("evaluation-labels").files[0]) body.append("labels", byId("evaluation-labels").files[0]);
  loadDataset("/api/upload", body);
});
sampleButton.addEventListener("click", () => loadDataset("/api/sample"));
modelSelect.addEventListener("change", showModelControls);

trainButton.addEventListener("click", async () => {
  const modelType = modelSelect.value;
  const parameters = { model_type: modelType };
  if (!isSupervised(modelType)) {
    if (!contamination.reportValidity()) return;
    parameters.contamination = contamination.valueAsNumber / 100;
  }
  busy = true;
  updateControls();
  clearEvaluation();
  status("train-status", `Training ${modelSelect.selectedOptions[0].textContent}…`);
  try {
    const { metrics } = await request("/api/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(parameters),
    });
    showMetrics(metrics);
    await showAlerts(modelType);
  } catch (error) {
    status("train-status", error.message, true);
  } finally {
    busy = false;
    updateControls();
  }
});

const scanDetector = byId("scan-detector");
const scanPageSize = 50;
let activeScan;
let scanOffset = 0;
let scanPageAlerts = [];
const scanExtraFeature = byId("scan-extra-feature");
const trafficMeasures = {
  proto: "Protocol", service: "Service", state: "Connection state",
  spkts: "Source packets", dpkts: "Destination packets",
  sbytes: "Source bytes", dbytes: "Destination bytes", dur: "Flow duration", rate: "Packet rate",
};
const displayedTraffic = ["proto", "spkts", "dpkts", "sbytes", "dbytes", "rate"];
const featureLabel = field => trafficMeasures[field] ?? field;
const featureValue = value => value == null ? "Missing" : String(
  typeof value === "number" ? formatCount(value) : value
);

function showScanPage(alerts, offset) {
  scanPageAlerts = alerts;
  const table = byId("scan-rows");
  table.replaceChildren();
  const supervised = isSupervised(activeScan.model_type);
  const extra = scanExtraFeature.value;
  const extraHeading = byId("scan-extra-heading");
  extraHeading.hidden = !extra;
  extraHeading.textContent = extra;
  const trafficFields = extra ? [...displayedTraffic, extra] : displayedTraffic;
  byId("scan-score-heading").textContent = supervised ? "Predicted attack probability" : "Anomaly score";
  for (const alert of alerts) {
    const score = supervised ? formatPercent(-alert.anomaly_score) : alert.anomaly_score.toFixed(4);
    const row = table.insertRow();
    fillCells(row, [alert.data_row]);
    if (alert.traffic.first_packet != null) {
      const detail = document.createElement("small");
      detail.className = "signal-reference";
      detail.textContent = `Packet ${alert.traffic.first_packet} · ${alert.traffic.src_ip} → ${alert.traffic.dst_ip}`;
      row.lastElementChild.append(detail);
    }
    const signalCell = row.insertCell();
    const signal = alert.feature_signal;
    if (signal) {
      signalCell.textContent = `${featureLabel(signal.feature)}: ${featureValue(signal.value)}`;
      signalCell.classList.add("signal-cell");
      const reference = document.createElement("small");
      reference.className = "signal-reference";
      reference.textContent = `Typical in training: ${featureValue(signal.reference_value)}`;
      signalCell.append(reference);
    } else {
      signalCell.textContent = "No clear single feature";
    }
    for (const field of trafficFields) {
      fillCells(row, [alert.traffic[field]]);
      if (field === signal?.feature) row.lastElementChild.classList.add("signal-cell");
    }
    fillCells(row, [score]);
  }
  scanOffset = offset;
  byId("scan-results").hidden = alerts.length === 0;
  byId("scan-explanation").hidden = alerts.length === 0;
  byId("scan-pagination").hidden = alerts.length === 0;
  byId("scan-previous").disabled = offset === 0;
  byId("scan-more").disabled = offset + alerts.length >= activeScan.anomalies_detected;
  status("scan-page-status", `Alerts ${formatCount(offset + 1)}–${formatCount(offset + alerts.length)} of ${formatCount(activeScan.anomalies_detected)}`);
}

function configureScanExport(result) {
  byId("scan-export-tools").hidden = !result.anomalies_detected;
  byId("scan-download").href = `/api/scan/${result.scan_id}/export`;
  const fields = result.features.filter(field => !displayedTraffic.includes(field));
  const topFeature = result.top_anomalies.find(alert => fields.includes(alert.feature_signal?.feature))
    ?.feature_signal.feature;
  scanExtraFeature.replaceChildren();
  for (const value of ["", ...fields]) {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value || "None";
    scanExtraFeature.append(option);
  }
  scanExtraFeature.value = topFeature ?? "";
  scanExtraFeature.disabled = fields.length === 0;
}

scanExtraFeature.addEventListener("change", () => {
  if (activeScan) showScanPage(scanPageAlerts, scanOffset);
});

async function loadScanPage(offset) {
  const scan = activeScan;
  byId("scan-previous").disabled = true;
  byId("scan-more").disabled = true;
  try {
    const { alerts } = await request(`/api/scan/${scan.scan_id}/alerts?offset=${offset}`);
    if (scan === activeScan) showScanPage(alerts, offset);
  } catch (error) {
    if (scan !== activeScan) return;
    status("scan-page-status", error.message, true);
    byId("scan-previous").disabled = scanOffset === 0;
    byId("scan-more").disabled = scanOffset + scanPageSize >= scan.anomalies_detected;
  }
}
byId("scan-previous").addEventListener("click", () => loadScanPage(scanOffset - scanPageSize));
byId("scan-more").addEventListener("click", () => loadScanPage(scanOffset + scanPageSize));

function showScanStatistics(result) {
  for (const [id, count] of Object.entries({
    "scan-total": result.total_records,
    "scan-flagged": result.anomalies_detected,
    "scan-unflagged": result.total_records - result.anomalies_detected,
  })) byId(id).textContent = formatCount(count);
  byId("scan-share").textContent = formatPercent(result.anomaly_percentage / 100);
  byId("scan-summary").hidden = false;
  byId("scan-overview-text").textContent =
    `${result.filename} · ${result.model_name} · ${formatCount(result.total_records)} flows scanned · ${formatCount(result.anomalies_detected)} flagged (${formatPercent(result.anomaly_percentage / 100)})`;
  byId("scan-overview").hidden = false;

  const protocols = byId("scan-protocol-rows");
  protocols.replaceChildren();
  for (const item of result.protocols) {
    fillCells(protocols.insertRow(), [item.name, item.total, item.flagged, formatPercent(item.flagged / item.total)]);
  }
  byId("scan-protocols").hidden = !result.protocols.length;
  byId("scan-protocol-caption").textContent = result.protocol_count > result.protocols.length
    ? `Alerts by protocol (top ${result.protocols.length} of ${result.protocol_count})` : "Alerts by protocol";

  const comparisons = byId("scan-comparison-rows");
  comparisons.replaceChildren();
  for (const item of result.comparisons) {
    fillCells(comparisons.insertRow(), [featureLabel(item.field), item.training_median, item.flagged_median, item.unflagged_median]);
  }
  byId("scan-comparisons").hidden = !result.comparisons.length;
  const leading = result.protocols[0];
  let summary = "Review the ranked rows and check the original traffic details.";
  if (!result.anomalies_detected) {
    summary = "No flows were flagged in this scan.";
  } else if (leading?.flagged && leading.name !== "Unknown") {
    summary = `${leading.name.toUpperCase()} had the most flagged flows: ${formatCount(leading.flagged)} out of ${formatCount(leading.total)} scanned for that protocol.`;
  }
  byId("scan-pattern-summary").textContent = summary;
  byId("scan-patterns").hidden = false;
}

function showScanNextSteps(result) {
  const steps = byId("scan-next-steps");
  steps.replaceChildren();
  const leading = result.protocols.find(protocol => protocol.flagged && protocol.name !== "Unknown");
  const first = result.top_anomalies[0];
  const signal = first?.feature_signal;
  const tips = [];
  if (!first) {
    tips.push("The scan found no flagged rows. If you’re investigating a specific time or device, check its logs and scan a file that includes that traffic.");
    tips.push("Compare against a separate reference file of known normal traffic if the uploaded file may already contain widespread unusual activity.");
  } else {
    tips.push(`Start with data row ${formatCount(first.data_row)}. In the original CSV, count from the first row after the header. Use the timestamp and endpoints from that row, if available, to find the matching firewall or flow logs.`);
    if (signal) {
      tips.push(`Check ${featureLabel(signal.feature)} first. This row had ${featureValue(signal.value)}, compared with ${featureValue(signal.reference_value)} in the training data. Compare with flows from the same host and service. Check whether an expected transfer, backup, or other scheduled activity explains the difference.`);
    }
    if (leading) {
      tips.push(`Review the ${formatCount(leading.flagged)} flagged ${leading.name.toUpperCase()} flows for repeated hosts, destinations, or times. A cluster around one device gives you a specific place to check endpoint and firewall logs.`);
    }
    if (result.anomaly_percentage >= 20) {
      tips.push(`${formatPercent(result.anomaly_percentage / 100)} of rows were flagged. Confirm the scan and reference files use the same units and reflect comparable traffic. Try a known-normal reference from a similar time window before treating the whole batch as suspicious.`);
    }
    tips.push("If the matching logs show activity you cannot explain, record the row number, time, endpoints, and evidence, then follow your incident escalation process.");
  }
  for (const tip of tips) {
    const item = document.createElement("li");
    item.textContent = tip;
    steps.append(item);
  }
  byId("scan-next").hidden = false;
}

function showScanFileHelp() {
  const capture = captureFile(byId("scan-file").files[0]);
  status("scan-detector-help", isSupervised(scanDetector.value)
    ? (capture ? "Uses the flow measurements shared by the capture and labeled reference. Leave blank to use the built-in UNSW-NB15 reference, or add labeled reference flows." : "Use a labeled reference CSV with matching columns, or leave blank for UNSW-NB15. Capture references need a separate label CSV.")
    : "Leave blank to learn from the file being scanned, or add a mostly normal CSV or capture reference. At least 20 varied flows are needed to learn a baseline.");
}
scanDetector.addEventListener("change", showScanFileHelp);
byId("scan-file").addEventListener("change", showScanFileHelp);
byId("scan-reference").addEventListener("change", () => {
  byId("scan-reference-tools").hidden = !captureFile(byId("scan-reference").files[0]);
  byId("scan-reference-labels").value = "";
});
byId("reference-convert").addEventListener("click", () => downloadConverted(byId("scan-reference").files[0], "scan-detector-help"));

byId("scan-form").addEventListener("submit", async event => {
  event.preventDefault();
  if (scanning) return;
  const file = byId("scan-file").files[0];
  if (!file) return;
  const body = new FormData();
  body.append("file", file);
  body.append("model_type", scanDetector.value);
  const referenceInput = byId("scan-reference");
  if (referenceInput.files[0]) body.append("reference", referenceInput.files[0]);
  if (byId("scan-reference-labels").files[0]) body.append("reference_labels", byId("scan-reference-labels").files[0]);
  scanning = true;
  byId("scan-file").disabled = true;
  byId("scan-button").disabled = true;
  scanDetector.disabled = true;
  referenceInput.disabled = true;
  byId("scan-columns").hidden = true;
  byId("scan-results").hidden = true;
  byId("scan-explanation").hidden = true;
  byId("scan-export-tools").hidden = true;
  byId("scan-next").hidden = true;
  byId("scan-summary").hidden = true;
  byId("scan-overview").hidden = true;
  byId("scan-patterns").hidden = true;
  byId("scan-pagination").hidden = true;
  activeScan = null;
  status("scan-status", `Preparing ${scanDetector.selectedOptions[0].textContent} and scanning the file…`);
  window.location.hash = "#results-tab";
  try {
    const result = await request("/api/scan/automatic", { method: "POST", body });
    byId("scan-features").textContent = result.features.join(", ");
    byId("scan-columns").hidden = false;
    activeScan = result;
    showScanStatistics(result);
    configureScanExport(result);
    showScanPage(result.top_anomalies, 0);
    status("scan-status",
      `${result.model_name} scanned ${result.filename} using ${result.reference_filename} as its training data.`);
    showScanNextSteps(result);
  } catch (error) {
    status("scan-status", error.message, true);
  } finally {
    scanning = false;
    byId("scan-file").disabled = false;
    byId("scan-button").disabled = false;
    scanDetector.disabled = false;
    referenceInput.disabled = false;
  }
});

let monitorId = null;
let monitorFlows = 0;
let monitorAlerts = 0;
let monitorPackets = 0;
let monitorStarting = false;
let liveMetrics;

function showLiveMetric() {
  const metric = liveMetrics?.models[byId("monitor-model").value];
  if (!metric) return;
  const [[tn, fp]] = metric.confusion_matrix;
  const name = byId("monitor-model").value === liveMetrics.recommended ? "Recommended from offline validation. " : "";
  status("monitor-model-info",
    `${name}Official held-out benchmark: ${formatPercent(metric.precision)} precision, ${formatPercent(metric.recall)} recall, ${formatPercent(fp / (tn + fp))} false alarms among normal flows. Live results can differ.`);
}
byId("monitor-model").addEventListener("change", showLiveMetric);

async function loadLiveMetrics() {
  try {
    liveMetrics = await request("/api/monitor/models");
    if (!monitorId) byId("monitor-model").value = liveMetrics.recommended;
    const rows = byId("live-benchmark");
    for (const [id, label] of [["mlp","Neural network"],["random_forest","Random Forest"]]) {
      const m = liveMetrics.models[id];
      fillCells(rows.insertRow(), [label, formatPercent(m.precision), formatPercent(m.recall), formatPercent(m.f1_score), formatCount(m.confusion_matrix[0][1]), formatCount(m.confusion_matrix[1][0])]);
    }
    showLiveMetric();
  } catch (error) {
    status("monitor-model-info", error.message, true);
  }
}
loadLiveMetrics();

byId("monitor-refresh").addEventListener("click", async () => {
  try {
    const data = await request("/api/monitor/interfaces");
    const selector = byId("monitor-interface");
    selector.replaceChildren(new Option("Choose an interface", ""));
    for (const item of data.interfaces) selector.append(new Option(item.name, item.id));
    status("monitor-status", "Choose the interface connected to the network you want to monitor.");
  } catch (error) {
    status("monitor-status", error.message, true);
  }
});

function monitorControls(running) {
  for (const id of ["monitor-start", "monitor-refresh", "monitor-interface", "monitor-model"]) {
    byId(id).disabled = running;
  }
  byId("monitor-stop").disabled = !monitorId;
}

let stopRequested = false;

let completedWindows = 0;

function showSessionReport(activity) {
  const detector = byId("monitor-model").selectedOptions[0].textContent;
  const actionable = activity.filter(item => item.severity !== "Informational");
  const count = actionable.reduce((total, item) => total + item.flows, 0);
  const share = monitorFlows ? formatPercent(monitorAlerts / monitorFlows) : "0%";
  byId("session-totals").textContent = `${detector} evaluated ${formatCount(monitorFlows)} flows from ${formatCount(monitorPackets)} packets across ${completedWindows} completed capture windows. The model flagged ${formatCount(monitorAlerts)} (${share}).`;
  byId("session-verdict").textContent = count
    ? `${formatCount(count)} flows need review. Start with ${actionable[0].kind}. ${actionable[0].action}`
    : monitorFlows ? "No activity met the review criteria during this session." : "No IP flows were available to evaluate.";
  const rows = byId("session-activity");
  rows.replaceChildren();
  for (const item of activity) {
    fillCells(rows.insertRow(), [item.severity, item.kind, formatCount(item.groups_count), formatCount(item.flows), item.action]);
  }
  rows.closest("table").hidden = !activity.length;
  byId("session-report").hidden = false;
  byId("session-title").focus();
}

function applyTotals(result) {
  monitorFlows = result.flows;
  monitorPackets = result.packets;
  monitorAlerts = result.alerts;
  completedWindows = result.windows;
  byId("monitor-total").textContent = formatCount(monitorFlows);
  byId("monitor-alerts").textContent = formatCount(monitorAlerts);
  byId("monitor-packets").textContent = formatCount(monitorPackets);
  byId("monitor-share").textContent = formatPercent(monitorFlows ? monitorAlerts / monitorFlows : 0);
}

async function refreshMonitor() {
  if (stopRequested || monitorStarting) return;
  const state = await request("/api/monitor/status");
  if (stopRequested || monitorStarting || state.state === "idle") return;
  const changed = monitorId !== state.id || completedWindows !== state.windows;
  applyTotals(state);
  byId("monitor-model").value = state.model;
  showLiveMetric();
  if (state.state === "running") {
    monitorId = state.id;
    monitorControls(true);
    byId("session-report").hidden = true;
    status("monitor-status", `Monitoring interface ${state.interface} in the background. Completed windows: ${state.windows}. Latest capture and analysis: ${state.window_seconds}s, including ${state.analysis_seconds || 0}s of analysis.`);
    if (changed) await renderHistory();
  } else if (monitorId || byId("session-report").hidden) {
    const result = await request(`/api/monitor/${state.id}/stop`, {method:"POST"});
    showSessionReport(result.activity);
    status("monitor-status", state.error || "Monitoring stopped.");
    monitorId = null;
    monitorControls(false);
  }
}
async function watchMonitor() {
  try { await refreshMonitor(); } catch (error) { status("monitor-status", error.message, true); }
  setTimeout(watchMonitor, 2500);
}

byId("monitor-form").addEventListener("submit", async event => {
  event.preventDefault();
  if (monitorId || monitorStarting) return;
  monitorStarting = true;
  monitorControls(true);
  try {
    if (typeof Notification !== "undefined" && Notification.permission === "default") {
      Notification.requestPermission().catch(() => {});
    }
    const body = new FormData();
    body.append("interface", byId("monitor-interface").value);
    body.append("model_type", byId("monitor-model").value);
    status("monitor-status", "Starting monitoring…");
    const result = await request("/api/monitor/start", { method: "POST", body });
    monitorId = result.monitor_id;
    monitorFlows = monitorAlerts = monitorPackets = 0;

    byId("monitor-total").textContent = "0";
    byId("monitor-alerts").textContent = "0";
    byId("monitor-packets").textContent = "0";
    byId("monitor-share").textContent = "0%";
    byId("monitor-indicator").hidden = false;
    monitorControls(true);
    completedWindows = 0;
    stopRequested = false;
    byId("session-report").hidden = true;
    status("monitor-status", "Background capture started.");
  } catch (error) {
    status("monitor-status", error.message, true);
    monitorControls(false);
  } finally {
    monitorStarting = false;
  }
});

byId("monitor-stop").addEventListener("click", async () => {
  const id = monitorId;
  if (!id) return;
  stopRequested = true;
  byId("monitor-stop").disabled = true;
  status("monitor-status", "Finishing the current capture window…");
  try {

    const result = await request(`/api/monitor/${id}/stop`, { method: "POST" });
    applyTotals(result);
    showSessionReport(result.activity);
    await renderHistory();
    monitorId = null;
    status("monitor-status", "Monitoring stopped.");
  } catch (error) {
    status("monitor-status", error.message, true);
  } finally {
    stopRequested = false;
    monitorControls(false);
    byId("monitor-indicator").hidden = true;
  }
});

benchmarkButton.addEventListener("click", async () => {
  benchmarkButton.disabled = true;
  byId("comparison").hidden = true;
  byId("benchmark-insight").hidden = true;
  status("compare-status", "Training and evaluating four models…");
  try {
    const result = await request("/api/benchmark", { method: "POST" });
    const rows = byId("comparison-rows");
    rows.replaceChildren();
    for (const model of result.models) {
      const row = rows.insertRow();
      const name = document.createElement("th");
      name.scope = "row";
      name.textContent = model.name;
      row.append(name);
      const [[, falseAlarms], [missed, caught]] = model.confusion_matrix;
      fillCells(row, [model.training, model.precision.toFixed(3), model.recall.toFixed(3),
        model.f1_score.toFixed(3), caught, missed, falseAlarms]);
    }
    byId("comparison").hidden = false;
    const bestF1 = result.models.reduce((best, model) => model.f1_score > best.f1_score ? model : best);
    const fewestFalse = result.models.reduce((best, model) =>
      model.confusion_matrix[0][1] < best.confusion_matrix[0][1] ? model : best);
    byId("benchmark-summary").textContent =
      `${bestF1.name} had the highest F1 (${bestF1.f1_score.toFixed(3)}). ${fewestFalse.name} produced the fewest false alarms (${formatCount(fewestFalse.confusion_matrix[0][1])}).`;
    byId("benchmark-insight").hidden = false;
    status("compare-status",
      `${formatCount(result.test_records)} official test rows per model. Detectors trained on ${formatCount(result.training_records)} normal rows; classifiers trained on ${formatCount(result.supervised_training_records)} labeled rows.`);
  } catch (error) {
    status("compare-status", error.message, true);
  } finally {
    benchmarkButton.disabled = false;
  }
});

function showView() {
  const target = byId(window.location.hash.slice(1));
  const view = target?.closest("[data-view]") ?? byId("guide");
  for (const panel of document.querySelectorAll("[data-view]")) {
    panel.hidden = panel !== view;
  }
  for (const link of document.querySelectorAll(".rail nav a")) {
    if (link.hash === `#${view.id}`) {
      link.setAttribute("aria-current", "page");
    } else {
      link.removeAttribute("aria-current");
    }
  }
  if (target && target !== view && view.contains(target)) {
    target.scrollIntoView();
  } else {
    window.scrollTo({ top: 0, behavior: "instant" });
  }
}
window.addEventListener("hashchange", showView);
showView();

async function initialize() {
  busy = true;
  updateControls();
  try {
    const data = await request("/api/status");
    const connection = byId("connection");
    connection.textContent = "API connected";
    connection.classList.add("online");
    sampleAvailable = data.sample_available;
    sampleButton.title = sampleAvailable ? "" : "Generate the sample CSV in the data folder to enable this button.";
    benchmarkButton.disabled = !data.benchmark_available;
    status("compare-status", data.benchmark_available
      ? "Both files are ready. Run the comparison here without uploading a CSV."
      : "Put both files in the project’s data folder, then refresh this page.");
    if (data.dataset_info) showDataset(data.dataset_info);
    if (data.model_trained) {
      const { results } = await request("/api/results");
      modelSelect.value = results.model_type;
      showModelControls();
      contamination.value = Number((results.contamination * 100).toFixed(2));
      showMetrics(results.metrics);
      await showAlerts(results.model_type);
    }
  } catch (error) {
    const connection = byId("connection");
    connection.textContent = "Could not load API state";
    connection.classList.add("offline");
    status("upload-status", error.message, true);
  } finally {
    busy = false;
    updateControls();
  }
}
initialize();

let historyOffset = 0;
async function renderHistory() {
  const offset = historyOffset;
  const incidents = await request("/api/monitor/history?offset=" + offset);
  if (offset !== historyOffset) return;
  const rows = byId("monitor-rows");
  rows.replaceChildren();
  for (const item of incidents) {
    const row = rows.insertRow();
    fillCells(row, [new Date(item.last_seen * 1000).toLocaleString(), item.severity,
      item.kind, item.source, item.destination, item.occurrences, item.reason, item.action]);
    const select = document.createElement("select");
    select.setAttribute("aria-label", "Review " + item.kind + " from " + item.source);
    for (const verdict of ["Unreviewed","Expected","Suspicious","Unsure"]) select.add(new Option(verdict, verdict));
    select.value = item.verdict || "Unreviewed";
    row.insertCell().append(select);
    select.onchange = async () => {
      try {
        await request(`/api/monitor/review/${item.id}?verdict=${select.value}`, {method:"POST"});
        await renderHistory();
      } catch (error) { select.value = item.verdict || "Unreviewed"; status("monitor-status", error.message, true); }
    };
  }
  const comparison = await request("/api/monitor/comparison");
  byId("review-comparison").textContent = comparison.map(r =>
    `${r.verdict}: ${r.flows} reviewed flows in ${r.groups_count} groups. Neural network flagged ${r.mlp}; Random Forest flagged ${r.random_forest}.`
  ).join(" ") || "Mark a new alert group Expected or Suspicious to see the local comparison.";
  byId("history-back").disabled = offset === 0;
  byId("history-next").disabled = incidents.length < 100;
}
function loadHistory() {
  renderHistory().catch(error => status("monitor-status", error.message, true));
}
byId("history-back").onclick = () => { historyOffset = Math.max(0, historyOffset - 100); loadHistory(); };
byId("history-next").onclick = () => { historyOffset += 100; loadHistory(); };
loadHistory();

watchMonitor();
