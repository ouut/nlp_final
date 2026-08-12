/**
 * EN -> ZH translation with the ONNX-exported Transformer, running fully
 * client-side (onnxruntime-web, WASM/WebGPU).
 *
 * Works both in the browser (pass the global `ort` from the CDN script) and
 * in Node (import `onnxruntime-web` and pass it in), so the same code can be
 * integration-tested.
 */

const BOS = 2, EOS = 3, PAD = 0, UNK = 1;
const MAX_LEN = 64;
const BEAM_SIZE = 4;
const LENGTH_PENALTY = 0.6;

/** Create a translator from preloaded JSON assets. */
export function createTranslator(ort, assets) {
  const { vocab, merges, zhChars } = assets;

  const mergeRank = new Map();
  merges.forEach(([a, b], i) => mergeRank.set(a + b, i));

  /**
   * BPE-encode an English sentence. The tokenizers `Whitespace` pre-
   * tokenizer splits on word boundaries -- runs of word characters
   * (\\w+) or runs of punctuation ([^\\w\\s]+) -- and BPE merges apply
   * within each run. Replicated here with Unicode-aware regexes.
   */
  function bpeEncode(sentence) {
    const text = sentence.trim().toLowerCase();
    const pieces = text.match(/[\p{L}\p{N}_]+|[^\p{L}\p{N}_\s]+/gu) ?? [];
    const ids = [];
    for (const piece of pieces) {
      const chars = [...piece]; // code points
      while (chars.length > 1) {
        let bestIdx = -1, bestRank = Infinity;
        for (let i = 0; i < chars.length - 1; i++) {
          const rank = mergeRank.get(chars[i] + chars[i + 1]);
          if (rank !== undefined && rank < bestRank) {
            bestRank = rank;
            bestIdx = i;
          }
        }
        if (bestIdx === -1) break;
        chars.splice(bestIdx, 2, chars[bestIdx] + chars[bestIdx + 1]);
      }
      const token = chars.join("");
      ids.push(vocab[token] !== undefined ? vocab[token] : UNK);
    }
    return ids;
  }

  /** Token ids -> Chinese string. */
  function decodeZh(ids) {
    let out = "";
    for (const id of ids) {
      if (id === EOS) break;
      if (id < 4) continue; // pad / unk / bos
      out += zhChars[id] ?? "";
    }
    return out;
  }

  /**
   * Row-wise log-softmax (numerically stable). All arithmetic is pinned to
   * float32 with Math.fround to mirror torch's float32 log_softmax, so beam
   * rankings match the PyTorch reference (double precision would flip
   * near-tie candidates).
   */
  function logSoftmaxOffsets(row) {
    let m = -Infinity;
    for (let i = 0; i < row.length; i++) m = Math.max(m, row[i]);
    let s = 0;
    for (let i = 0; i < row.length; i++) {
      s = Math.fround(s + Math.fround(Math.exp(Math.fround(row[i] - m))));
    }
    return { offset: Math.fround(Math.fround(Math.log(s)) + m) };
  }

  function tgtMaskData(batch, t) {
    const data = new Float32Array(batch * t * t);
    for (let b = 0; b < batch; b++) {
      for (let i = 0; i < t; i++) {
        for (let j = 0; j <= i; j++) data[(b * t + i) * t + j] = 1;
      }
    }
    return data;
  }

  /** Run the encoder once for a token-id sequence (batch 1). */
  async function encode(encSession, ids) {
    const src = new ort.Tensor(
      "int64", BigInt64Array.from(ids, (x) => BigInt(x)), [1, ids.length],
    );
    const srcMask = new ort.Tensor(
      "float32", new Float32Array(ids.length).fill(1), [1, 1, 1, ids.length],
    );
    const out = await encSession.run({ src, src_mask: srcMask });
    return { memory: out.memory, srcMask };
  }

  async function decoderStep(decSession, memory, srcMask, beams) {
    const batch = beams.length;
    const t = beams[0].length;
    const vocabSize = zhChars.length;

    const tgtData = new BigInt64Array(batch * t);
    beams.forEach((beam, b) => {
      for (let i = 0; i < t; i++) tgtData[b * t + i] = BigInt(beam[i]);
    });

    // memory/source mask expanded to the batch of beams.
    const memData = new Float32Array(memory.data); // [1, seq, d]
    const seq = memory.dims[1], d = memory.dims[2];
    const memBatch = new Float32Array(batch * seq * d);
    for (let b = 0; b < batch; b++) memBatch.set(memData, b * seq * d);
    const smData = new Float32Array(srcMask.data);
    const smBatch = new Float32Array(batch * 1 * 1 * seq);
    for (let b = 0; b < batch; b++) smBatch.set(smData, b * seq);

    const feeds = {
      tgt: new ort.Tensor("int64", tgtData, [batch, t]),
      memory: new ort.Tensor("float32", memBatch, [batch, seq, d]),
      src_mask: new ort.Tensor("float32", smBatch, [batch, 1, 1, seq]),
      tgt_mask: new ort.Tensor("float32", tgtMaskData(batch, t), [batch, 1, t, t]),
    };
    const out = await decSession.run(feeds);
    return out.logits; // [batch, t, vocabSize]
  }

  /** Beam search (width 4, length penalty 0.6) — mirrors src/model.py. */
  async function beamSearch(encSession, decSession, ids) {
    const { memory, srcMask } = await encode(encSession, ids);
    const vocabSize = zhChars.length;

    let beams = Array.from({ length: BEAM_SIZE }, () => [BOS]);
    let scores = new Float64Array(BEAM_SIZE).fill(-Infinity);
    scores[0] = 0;
    let finished = new Array(BEAM_SIZE).fill(false);

    for (let step = 0; step < MAX_LEN; step++) {
      const t = beams[0].length;
      const logits = await decoderStep(decSession, memory, srcMask, beams);
      const data = logits.data; // Float32Array [batch, t, vocabSize]

      // Candidates: (beam, token) pairs; keep the top BEAM_SIZE.
      const lp = Math.pow((5 + step) / 6, LENGTH_PENALTY);
      let best = [];
      for (let b = 0; b < BEAM_SIZE; b++) {
        const base = (b * t + (t - 1)) * vocabSize;
        const row = data.subarray(base, base + vocabSize);
        if (finished[b]) {
          const cand = (scores[b] + 0) / lp; // only extend with <pad>
          best.push({ score: cand, beam: b, tok: PAD });
          continue;
        }
        const { offset } = logSoftmaxOffsets(row);
        for (let v = 0; v < vocabSize; v++) {
          const cand = (scores[b] + (row[v] - offset)) / lp;
          if (cand === -Infinity) continue;
          // insert into sorted best list (descending)
          if (best.length < BEAM_SIZE || cand > best[best.length - 1].score) {
            best.push({ score: cand, beam: b, tok: v });
            best.sort((x, y) => y.score - x.score);
            if (best.length > BEAM_SIZE) best.length = BEAM_SIZE;
          }
        }
      }

      const newBeams = [], newScores = new Float64Array(BEAM_SIZE);
      const newFinished = [];
      for (let i = 0; i < BEAM_SIZE; i++) {
        const { score, beam, tok } = best[i];
        newBeams.push([...beams[beam], tok]);
        newScores[i] = score * lp;
        newFinished.push(finished[beam] || tok === EOS);
      }
      beams = newBeams;
      scores = newScores;
      finished = newFinished;
      if (finished.every(Boolean)) break;
    }

    let bestIdx = 0;
    for (let i = 1; i < BEAM_SIZE; i++) if (scores[i] > scores[bestIdx]) bestIdx = i;
    return decodeZh(beams[bestIdx]);
  }

  return { bpeEncode, decodeZh, beamSearch };
}

/** Free third-party back-translation (ZH -> EN) with provider fallback. */
export async function backTranslate(text) {
  const providers = [
    async () => {
      const url = "https://translate.googleapis.com/translate_a/single" +
        `?client=gtx&sl=zh-CN&tl=en&dt=t&q=${encodeURIComponent(text)}`;
      const r = await fetch(url);
      if (!r.ok) throw new Error("google failed");
      const data = await r.json();
      return data[0].map((seg) => seg[0]).join("");
    },
    async () => {
      const url = "https://api.mymemory.translated.net/get" +
        `?q=${encodeURIComponent(text)}&langpair=zh-CN%7Cen`;
      const r = await fetch(url);
      if (!r.ok) throw new Error("mymemory failed");
      const data = await r.json();
      return data.responseData.translatedText;
    },
  ];
  for (const fn of providers) {
    try {
      return await fn();
    } catch (e) {
      /* try next provider */
    }
  }
  return "(back-translation unavailable)";
}
