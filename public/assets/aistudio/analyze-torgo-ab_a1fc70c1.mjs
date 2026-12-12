import fs from "node:fs";
import path from "node:path";

const input = path.resolve(
  "evaluation/results/pilot-summary-2026-12-12T18-22-50-445Z.json"
);

const outputDir = path.resolve("evaluation/results");

function normalize(text) {
  return String(text ?? "")
    .toLowerCase()
    .replace(/[^\p{L}\p{N}' ]/gu, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function words(text) {
  const normalized = normalize(text);
  return normalized ? normalized.split(" ") : [];
}

function editDistance(reference, hypothesis) {
  const previous = Array.from(
    { length: hypothesis.length + 1 },
    (_, i) => i
  );

  for (let i = 1; i <= reference.length; i++) {
    const current = [i];

    for (let j = 1; j <= hypothesis.length; j++) {
      const cost = reference[i - 1] === hypothesis[j - 1] ? 0 : 1;

      current[j] = Math.min(
        previous[j] + 1,
        current[j - 1] + 1,
        previous[j - 1] + cost
      );
    }

    for (let j = 0; j <= hypothesis.length; j++) {
      previous[j] = current[j];
    }
  }

  return previous[hypothesis.length];
}

function getSuggestions(condition) {
  const suggestions = condition?.output?.suggestions;

  if (!Array.isArray(suggestions)) return [];

  return suggestions
    .map(item => normalize(item?.text))
    .filter(Boolean);
}

function exactMatch(candidate, groundTruth) {
  return normalize(candidate) === normalize(groundTruth);
}

const data = JSON.parse(fs.readFileSync(input, "utf8"));

const completed = data.filter(item => !item.error);
const failed = data.filter(item => item.error);

let totalReferenceWords = 0;
let totalASRErrors = 0;

const rows = completed.map(item => {
  const reference = words(item.groundTruth);
  const transcript = words(item.asrTranscript);

  const asrErrors = editDistance(reference, transcript);

  totalReferenceWords += reference.length;
  totalASRErrors += asrErrors;

  const A = getSuggestions(item.conditionA);
  const B = getSuggestions(item.conditionB);

  const ATop1 = A.length > 0 && exactMatch(A[0], item.groundTruth);
  const BTop1 = B.length > 0 && exactMatch(B[0], item.groundTruth);

  const ATop3 = A.some(candidate =>
    exactMatch(candidate, item.groundTruth)
  );

  const BTop3 = B.some(candidate =>
    exactMatch(candidate, item.groundTruth)
  );

  return {
    sampleId: item.sampleId,
    speaker: item.speaker,
    category: reference.length === 1 ? "SingleWord" : "Multiword",
    groundTruth: normalize(item.groundTruth),
    asrTranscript: normalize(item.asrTranscript),
    asrErrors,
    referenceWords: reference.length,
    asrWER: reference.length ? asrErrors / reference.length : null,
    ACount: A.length,
    BCount: B.length,
    ATop1,
    BTop1,
    ATop3,
    BTop3,
    IPAImprovedTop1: !ATop1 && BTop1,
    IPARegressedTop1: ATop1 && !BTop1,
    IPAImprovedTop3: !ATop3 && BTop3,
    IPARegressedTop3: ATop3 && !BTop3
  };
});

function percentage(count, total) {
  return total ? Number((count / total * 100).toFixed(2)) : null;
}

function count(predicate) {
  return rows.filter(predicate).length;
}

const summary = {
  source: path.basename(input),
  totalRecordings: data.length,
  completedComparisons: completed.length,
  failedRecordings: failed.length,

  asr: {
    totalReferenceWords,
    totalErrors: totalASRErrors,
    corpusWER: totalReferenceWords
      ? Number((totalASRErrors / totalReferenceWords).toFixed(4))
      : null
  },

  conditionA: {
    top1Correct: count(row => row.ATop1),
    top1Accuracy: percentage(count(row => row.ATop1), rows.length),
    top3Coverage: percentage(count(row => row.ATop3), rows.length),
    emptyCandidateLists: count(row => row.ACount === 0)
  },

  conditionB: {
    top1Correct: count(row => row.BTop1),
    top1Accuracy: percentage(count(row => row.BTop1), rows.length),
    top3Coverage: percentage(count(row => row.BTop3), rows.length),
    emptyCandidateLists: count(row => row.BCount === 0)
  },

  ipaImpact: {
    improvedTop1: count(row => row.IPAImprovedTop1),
    regressedTop1: count(row => row.IPARegressedTop1),
    improvedTop3: count(row => row.IPAImprovedTop3),
    regressedTop3: count(row => row.IPARegressedTop3)
  },

  failedSamples: failed.map(item => ({
    sampleId: item.sampleId ?? null,
    error: item.error
  })),

  sampleResults: rows
};

const timestamp = new Date().toISOString().replace(/[:.]/g, "-");

const jsonPath = path.join(
  outputDir,
  `torgo-analysis-${timestamp}.json`
);

const csvPath = path.join(
  outputDir,
  `torgo-analysis-${timestamp}.csv`
);

fs.writeFileSync(jsonPath, JSON.stringify(summary, null, 2), "utf8");

const columns = Object.keys(rows[0] ?? {});

const escapeCsv = value => {
  const text = String(value ?? "");
  return `"${text.replace(/"/g, '""')}"`;
};

const csv = [
  columns.join(","),
  ...rows.map(row => columns.map(key => escapeCsv(row[key])).join(","))
].join("\n");

fs.writeFileSync(csvPath, csv, "utf8");

console.log("\n========== TORGO A/B ANALYSIS ==========\n");

console.log(`Total recordings: ${summary.totalRecordings}`);
console.log(`Completed: ${summary.completedComparisons}`);
console.log(`Failed: ${summary.failedRecordings}`);

console.log("\nASR");
console.log(`Corpus WER: ${(summary.asr.corpusWER * 100).toFixed(2)}%`);

console.log("\nCONDITION A — WITHOUT IPA");
console.log(`Top-1 accuracy: ${summary.conditionA.top1Accuracy}%`);
console.log(`Top-3 coverage: ${summary.conditionA.top3Coverage}%`);
console.log(`Empty candidate lists: ${summary.conditionA.emptyCandidateLists}`);

console.log("\nCONDITION B — WITH IPA");
console.log(`Top-1 accuracy: ${summary.conditionB.top1Accuracy}%`);
console.log(`Top-3 coverage: ${summary.conditionB.top3Coverage}%`);
console.log(`Empty candidate lists: ${summary.conditionB.emptyCandidateLists}`);

console.log("\nIPA IMPACT");
console.log(`Top-1 improvements: ${summary.ipaImpact.improvedTop1}`);
console.log(`Top-1 regressions: ${summary.ipaImpact.regressedTop1}`);
console.log(`Top-3 improvements: ${summary.ipaImpact.improvedTop3}`);
console.log(`Top-3 regressions: ${summary.ipaImpact.regressedTop3}`);

console.log("\nSAMPLE-LEVEL RESULTS");

console.table(rows.map(row => ({
  ID: row.sampleId,
  ASR_WER: row.asrWER === null
    ? "N/A"
    : `${(row.asrWER * 100).toFixed(1)}%`,
  A_Top1: row.ATop1,
  B_Top1: row.BTop1,
  A_Top3: row.ATop3,
  B_Top3: row.BTop3
})));

console.log("\nSaved reports:");
console.log(jsonPath);
console.log(csvPath);
