# Error Analysis: EN -> ZH Translation

Model: `/Users/cc/projects/nlp_final/models/best.pt` | analysis sample: 300 sentences (beam) | full-test greedy BLEU=30.46 | sample beam BLEU=36.24

## Error category distribution (all test sentences)

| Category | Count | Share |
|---|---|---|
| semantic / word order | 255 | 85.0% |
| long sentence | 26 | 8.7% |
| repetition | 11 | 3.7% |
| untranslated words | 7 | 2.3% |
| missing information | 1 | 0.3% |

## Worst translations (by sentence-level chrF)

| # | chrF | Category | Source (EN) | Reference (ZH) | Prediction (ZH) |
|---|---|---|---|---|---|
| 1 | 0.9 | semantic / word order | should we order the steamed perch or the beef with oyster sa | 叫个清蒸鲈鱼好呢，还是蚝油牛肉好？ | 我们应该搭配精通、吃礼物或者以搭配面吗？ |
| 2 | 2.1 | untranslated words | i use yan garments as my plain robe, and turn liqiu into rui | 以兖衣为褋兮，以黎邱为墟。 | 我用Fantersttirantikory表示，变成严厉。 |
| 3 | 2.2 | long sentence | at juancheng, dong'e, and fan counties, thanks to the strate | 其鄄城、东阿、范县三处，赖荀彧、程昱二人设计相连，死守城郭。 | 胡安把东西号都号成，从传统规模杀害的丝线部落到风平衡，然后传染到航行。 |
| 4 | 2.6 | semantic / word order | then they displayed all the book titles publicly and banned  | 然后又把各书名揭示通衢，永远禁止贩卖。 | 那时他们显示了所有的公共场合禁都关门。 |
| 5 | 3.0 | semantic / word order | metals contract when they cool. | 金属冷却的时候会收缩。 | 他们往酷时遇到了合同。 |
| 6 | 3.2 | semantic / word order | londoners call the subway "the tube." | 伦敦人把捷运叫做「The Tube」 | 伦敦将地铁踢出“地铁。” |
| 7 | 3.9 | semantic / word order | that’s why i keep losing. | 所以我才会一直输。 | 这就是我要丢。 |
| 8 | 4.2 | untranslated words | marg adjusted her desk. | 玛格摆正书桌。 | Marg和她收到了桌子。 |
| 9 | 4.2 | semantic / word order | james cameron personally did the official promotion! | 卡神亲自官宣！ | 詹姆斯真是依赖性的官员！ |
| 10 | 4.2 | long sentence | this job still has to be done by me. no one else can handle  | 这活儿还得俺来弄，别人可不行。 | 这份工作还必须被我做完。没有人能做到。 |
| 11 | 4.3 | semantic / word order | it still costs energy to chop it off. | 还要花能量砍掉。 | 现在还差不快。 |
| 12 | 4.6 | repetition | when traveling to hsinchu, you must not miss the beautiful c | 去新竹旅游，不可错过清大、交大校园的美景。 | 当进国时，你要错过国度时，你不能适合国国国国国人。 |
| 13 | 4.9 | long sentence | now is the critical moment. please stop being so stubborn an | 现在正是关键的时候了，请不要还那么死脑筋，丝毫不知权变。 | 现在是危险的,请即使用到光线，麻烦您无法适应对方式。 |
| 14 | 5.1 | semantic / word order | i felt her gaze from behind. | 背后感受到她的目光。 | 我感觉她正下高白。 |
| 15 | 5.2 | semantic / word order | is it believable? | 可信吗？ | 它是不是幸运的？ |
| 16 | 5.4 | semantic / word order | i shiver just thinking about snakes. | 一想到蛇就发颤。 | 我刚发抖。 |
| 17 | 5.4 | semantic / word order | i like how what the car? combines racing with fun puzzle gam | 我喜欢《WHAT THE CAR?》将赛车与有趣的益智游戏和探索相结合。 | 我喜欢怎么样的车赛跑著，比赛跑著解决。 |
| 18 | 5.5 | untranslated words | tsung-han was recently transferred to the kaohsiung branch,  | 宗翰最近被调去高雄分公司，听说待遇不错。 | Sacy最近换了红色的单词，听到树枝上，我听到了好处。 |
| 19 | 5.6 | semantic / word order | guards! slap that vile woman's face! | 来人，给我掌这贱女人嘴巴！ | 留神！让女人的脸。 |
| 20 | 5.7 | long sentence | stretching is an important part of exercise that should not  | 拉伸是运动前后不可忽略的重要环节。 | 阿里到了一部分的运动，不应该无视的方面。 |
| 21 | 5.7 | semantic / word order | are you afraid of nights with thunder and lightning? | 妳怕不怕雷电交加的夜晚？ | 你害怕闪电，雷击吗？ |
| 22 | 6.1 | long sentence | housing prices in hsinchu city have risen sharply due to the | 新竹市区的房价因为科技产业聚集而水涨船高。 | 住在物价上的新建美洲大幅增长，因为专业专业保持生活。 |
| 23 | 6.4 | repetition | this braised pork is still too watery. cook it for another t | 这卤肉还是太稀了，再煮十分钟，让汤汁浓稠一些，这样味道才能更好地留在肉上。 | 这些牛肉组织太过，用另一分钟的速度，以及用来做一点的味道油味道的味道歉。 |
| 24 | 6.4 | semantic / word order | how sweet of you, babe. | 好贴心啊，宝宝。 | 你好甜，坐著。 |
| 25 | 6.4 | semantic / word order | at dusk, the sky glows with a purple light. | 傍晚时分，天空泛著紫色的光。 | 降临时亮,天空很低。 |

## Failure modes

### 1. Semantic / word-order errors (the dominant category)

Most errors are subtle semantic ones rather than gross generation
failures. Recurring sub-patterns:

- **Polysemy mis-disambiguation.** "metals contract when they cool" →
  "他们往酷时遇到了合同" — "contract" was read as the noun (合同) instead
  of the verb (收缩). The model sees no world knowledge; it relies purely
  on distributional statistics of the 74k training pairs, where 合同 is
  simply the more frequent translation.
- **Function-word structure.** "then they displayed all the book titles
  publicly and banned..." → "那时他们显示了所有的公共场合禁都关门" — the
  model loses the argument structure of longer English clauses and
  substitutes high-frequency collocations that individually make sense.
- **Missing modifiers / under-translation.** "i shiver just thinking about
  snakes" → "我刚发抖。" — "just thinking about snakes" collapsed into 刚;
  "i felt her gaze from behind" → "我感觉她正下高白。" — ungrammatical
  filler generated after a correct beginning (我感觉她...). Typical of a
  model trained on a small corpus: rare constructions are smoothed away.

### 2. Long-sentence degradation (8.7%)

Longer source sentences (top decile, ≥ 12 words) degrade visibly: dropped
clauses, invented content ("housing prices..." → "住在物价上的新建美洲大幅
增长"), and coherence loss across the sentence. With only 3 encoder layers
the model cannot propagate long-range dependencies well, and long
sentences are rare in Tatoeba (mean 6.9 words), so the model is
undertrained on them.

### 3. Repetition / degenerate loops (3.7%)

"当进国时，你要错过国度时，你不能适合国国国国国人。" — the decoder locks
onto a high-probability character and repeats it. This is the classic
autoregressive failure: once the beam commits to a token sequence with a
slightly inflated probability, feedback amplifies the error. Longer beam
widths, coverage penalties, or repetition penalties (n-gram blocking, as
in modern systems) would reduce this.

### 4. Untranslated words (2.3%)

Proper nouns and rare tokens are either kept in Latin script ("Marg",
"Sacy") or mangled ("Fantersttirantikory" — the source is a classical
Chinese poem in English transliteration, far outside the training
distribution). The BPE tokenizer has no mechanism for transliterating
names; a transliteration post-processor or a larger corpus would help.

### 5. Missing information (0.3%)

Rare truncation of the hypothesis relative to the reference, usually when
the decoder terminates on `<eos>` too early — a length/termination
calibration issue.

### Common causes and proposed improvements

1. **Data scale & domain.** 74k conversational pairs cannot cover literary
   Chinese (some Tatoeba test sentences are classical texts), proper nouns,
   or rare senses. → More data (OPUS corpora), domain filtering.
2. **Model capacity.** 3 layers / d=256 limits long-range dependency
   modeling. → Larger model or longer training with checkpoint averaging.
3. **Decoding.** Repetition loops are fixable at inference time with n-gram
   penalties — a pure software change, no retraining.
4. **Evaluation protocol.** char-level BLEU penalizes synonym choices (e.g.
   捷运 vs 地铁); chrF would reward partial matches, and a human evaluation
   of 20 sampled outputs would add another perspective.

