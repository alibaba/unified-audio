/* ============================================================
   QuarkAudio-Edit Demo Page · Data Definitions
   Real audio samples from audio_vs comparison directory.
   
   Key numbers (from paper):
   - 6 atomic operations: Add, Remove, Replace, Speed, Loudness, Order
   - 500K+ training triplets per epoch (150K offline + ~350K online)
   - 550K+ RAG index entries (FAISS)
   - 50K CoT instruction-decomposition pairs
   - FAD 3.27 (21.2% reduction over SmartDJ)
   - Inference: 9.85s (4.3× faster than AudioEditor)
   ============================================================ */

/* ---------- Complex Multi-Step Instructions ----------
   Each item provides: title, instruction, src, edited (ours), baselines, cot, plan
------------------------------------------------------------ */
const COMPLEX_DEMOS = [
  {
    title: 'Outdoor Concert Atmosphere',
    instruction: 'Transport this recording into the atmosphere of a live outdoor concert under the open sky.',
    src: 'assets/smartdj/whole_pipeline/0008_ori.wav',
    edited: 'assets/smartdj/whole_pipeline/0008_QuarkAudio-Edit.wav',
    baselines: [
      { name: 'SmartDJ',        audio: 'assets/smartdj/whole_pipeline/0008_smartdj.wav' },
      { name: 'MMEdit',         audio: 'assets/smartdj/whole_pipeline/0008_mmedit.wav' },
      { name: 'AudioEditor',    audio: 'assets/smartdj/whole_pipeline/0008_audioeditor.wav' },
      { name: 'SAO-Instruct',   audio: 'assets/smartdj/whole_pipeline/0008_SAO-Instruct.wav' },
    ],
    cot: 'The source contains a whistle sound, woman speaking, and a relatively quiet background. An outdoor concert scene requires the removal of distracting non-musical elements (the whistle is inconsistent with a concert setting), slight attenuation of speech so it recedes into the ambient crowd layer rather than dominating, and the addition of live instrumental sounds to establish a musical performance context. I will remove the whistle, reduce the woman speech by 2 dB to simulate distant audience chatter, and add guitar strumming panned left to create spatial depth typical of a live stage.',
    plan: [
      { op: 'remove', text: 'whistle sound' },
      { op: 'loud',   text: 'woman speech −2 dB' },
      { op: 'add',    text: 'guitar strumming at left (+2 dB)' },
    ],
  },
  {
    title: 'Metropolitan Rush-Hour Street',
    instruction: 'Reshape this into the bustling rhythm of a metropolitan street during rush hour.',
    src: 'assets/smartdj/whole_pipeline/0002_ori.wav',
    edited: 'assets/smartdj/whole_pipeline/0002_QuarkAudio-Edit.wav',
    baselines: [
      { name: 'SmartDJ',        audio: 'assets/smartdj/whole_pipeline/0002_smartdj.wav' },
      { name: 'MMEdit',         audio: 'assets/smartdj/whole_pipeline/0002_mmedit.wav' },
      { name: 'AudioEditor',    audio: 'assets/smartdj/whole_pipeline/0002_audioeditor.wav' },
      { name: 'SAO-Instruct',   audio: 'assets/smartdj/whole_pipeline/0002_SAO-Instruct.wav' },
    ],
    cot: 'The source contains temple bells, car engine, broadcast announcements, noisy crowd, and bird chirping. A metropolitan rush-hour street requires prominent urban-specific sounds (emergency sirens convey city urgency, footsteps indicate pedestrian density) while suppressing elements incompatible with a modern city center (temple bells and bird chirping suggest a quieter, non-urban setting). The engine should be attenuated to prevent it from masking the newly added foreground events. I will add distant sirens and pedestrian footsteps for spatial realism, reduce the engine rev, and remove the bell ringing and bird chirping entirely.',
    plan: [
      { op: 'add',    text: 'distant sirens at left (+3 dB)' },
      { op: 'add',    text: 'footsteps on pavement at right (+2 dB)' },
      { op: 'loud',   text: 'engine rev −2 dB' },
      { op: 'remove', text: 'bell ring' },
      { op: 'remove', text: 'bird chirping' },
    ],
  },
  {
    title: 'Corporate Office Soundscape',
    instruction: 'Transform this into the ambient soundscape of a busy corporate office during working hours.',
    src: 'assets/smartdj/whole_pipeline/0009_ori.wav',
    edited: 'assets/smartdj/whole_pipeline/0009_QuarkAudio-Edit.wav',
    baselines: [
      { name: 'SmartDJ',        audio: 'assets/smartdj/whole_pipeline/0009_smartdj.wav' },
      { name: 'MMEdit',         audio: 'assets/smartdj/whole_pipeline/0009_mmedit.wav' },
      { name: 'AudioEditor',    audio: 'assets/smartdj/whole_pipeline/0009_audioeditor.wav' },
      { name: 'SAO-Instruct',   audio: 'assets/smartdj/whole_pipeline/0009_SAO-Instruct.wav' },
    ],
    cot: 'The source contains tapping sounds, wind noise, female speech, and persistent ringing. A busy corporate office is strictly an indoor environment, so wind noise must be eliminated. Prominent female speech (+8 dB) simulates an active meeting or close-range conversation, which is characteristic of an open-plan workspace. The drilling sound is industrial and inappropriate for an office context. Adding phone ringing and boosting typewriter keystrokes introduces the signature auditory markers of a productive work environment with ongoing communication and documentation activity.',
    plan: [
      { op: 'remove', text: 'wind noise' },
      { op: 'loud',   text: 'female speech +8 dB' },
      { op: 'remove', text: 'drilling sound' },
      { op: 'add',    text: 'phone ringing at right (+3 dB)' },
      { op: 'loud',   text: 'typewriter +2 dB' },
    ],
  },
];

/* ---------- Baseline Comparison ----------
   Real multi-model comparison from audio_vs directory.
   Each item pairs one source + instruction with outputs from multiple systems.
------------------------------------------------------------ */
const BASELINE_DEMOS = [
  {
    title: 'Add: Heartbeat Singing',
    instruction: 'Add the sound of Heartbeat singing.',
    op: 'add',
    src: 'assets/audio_vs/0nZzsoe77Zk_ori.wav',
    gt: 'assets/audio_vs/0nZzsoe77Zk_ground_truth.wav',
    outputs: [
      { name: 'QuarkAudio-Edit',   path: 'assets/audio_vs/0nZzsoe77Zk__QuarkAudio-Edit.wav', ours: true },
      { name: 'MMEdit',            path: 'assets/audio_vs/0nZzsoe77Zk_mmedit.wav' },
      { name: 'AudioEditor',       path: 'assets/audio_vs/0nZzsoe77Zk_866e094e_AudioEditor.wav' },
      { name: 'SAO-Instruct',      path: 'assets/audio_vs/0nZzsoe77Zk_SAO-Instruct.wav' },
      { name: 'SmartDJ',           path: 'assets/audio_vs/0nZzsoe77Zk_smartdj_editor.wav' },
    ],
  },
  {
    title: 'Remove: Harmonica and Singing',
    instruction: 'Remove the sound of Harmonica and singing.',
    op: 'remove',
    src: 'assets/audio_vs/-xYsfYZOI-Y_add_mUtztENAXKQ_000000_remove_ori.wav',
    gt: 'assets/audio_vs/-xYsfYZOI-Y_add_mUtztENAXKQ_000000_Ground%20Truth.wav',
    outputs: [
      { name: 'QuarkAudio-Edit',   path: 'assets/audio_vs/-xYsfYZOI-Y_add_mUtztENAXKQ_000000__QuarkAudio-Edit.wav', ours: true },
      { name: 'MMEdit',            path: 'assets/audio_vs/-xYsfYZOI-Y_add_mUtztENAXKQ_000000_MMedit.wav' },
      { name: 'AudioEditor',       path: 'assets/audio_vs/-xYsfYZOI-Y_add_mUtztENAXKQ_000000_AudioEditor.wav' },
      { name: 'SAO-Instruct',      path: 'assets/audio_vs/-xYsfYZOI-Y_add_mUtztENAXKQ_000000_SAO-Instruct.wav' },
      { name: 'SmartDJ',           path: 'assets/audio_vs/-xYsfYZOI-Y_add_mUtztENAXKQ_000000_remove_smartdj_editor.wav' },
    ],
  },
  {
    title: 'Replace: Whistle → Baby Crying',
    instruction: 'Change the sound of Whistle blowing to the sound of Baby crying, Woman consoling.',
    op: 'replace',
    src: 'assets/audio_vs/-628WBAudFs_add_dZTXjShlFDo_000020_replace_ori.wav',
    gt: 'assets/audio_vs/-628WBAudFs_add_dZTXjShlFDo_000020_Ground%20Truth.wav',
    outputs: [
      { name: 'QuarkAudio-Edit',   path: 'assets/audio_vs/-628WBAudFs_add_dZTXjShlFDo_000020_QuarkAudio-Edit.wav', ours: true },
      { name: 'MMEdit',            path: 'assets/audio_vs/-628WBAudFs_add_dZTXjShlFDo_000020_MMedit.wav' },
      { name: 'AudioEditor',       path: 'assets/audio_vs/-628WBAudFs_add_dZTXjShlFDo_000020_AudioEditor.wav' },
      { name: 'SAO-Instruct',      path: 'assets/audio_vs/-628WBAudFs_add_dZTXjShlFDo_000020_SAO-Instruct.wav' },
    ],
  },
  {
    title: 'Speed: Slow Down Audio',
    instruction: 'Slow down the sound of Coin dropping, Rustling.',
    op: 'speed',
    src: 'assets/audio_vs/_429zJA1qvc_add_68SWNa2TUPI_000102_speed2_ori.wav',
    gt: 'assets/audio_vs/_429zJA1qvc_add_68SWNa2TUPI_000102_speed2_Ground_truth.wav',
    outputs: [
      { name: 'QuarkAudio-Edit',   path: 'assets/audio_vs/_429zJA1qvc_add_68SWNa2TUPI_000102_speed2_QuarkAudio-Edit.wav', ours: true },
      { name: 'MMEdit',            path: 'assets/audio_vs/_429zJA1qvc_add_68SWNa2TUPI_000102_speed2_MMedit.wav' },
      { name: 'SmartDJ',           path: 'assets/audio_vs/_429zJA1qvc_add_68SWNa2TUPI_000102_speed2_smartdj.wav' },
    ],
  },
  {
    title: 'Loudness: Volume Up',
    instruction: 'Turn up the volume of Livestock vocalizing.',
    op: 'loud',
    src: 'assets/audio_vs/_CZzm6jUxbo_add_5lLZXLW5knw_000004_low_LOUD_ori.wav',
    gt: 'assets/audio_vs/_CZzm6jUxbo_add_5lLZXLW5knw_000004_low_Ground%20Truth.wav',
    outputs: [
      { name: 'QuarkAudio-Edit',   path: 'assets/audio_vs/_CZzm6jUxbo_add_5lLZXLW5knw_000004_low_QuarkAudio-Edit.wav', ours: true },
      { name: 'MMEdit',            path: 'assets/audio_vs/_CZzm6jUxbo_add_5lLZXLW5knw_000004_low_MMedit.wav' },
      { name: 'SmartDJ',           path: 'assets/audio_vs/_CZzm6jUxbo_add_5lLZXLW5knw_000004_low_LOUD_smartdj.wav' },
    ],
  },
  {
    title: 'Order: Swap Segments',
    instruction: 'Swap the order of the two audio segments.',
    op: 'order',
    src: 'assets/audio_vs/0LcRpzwseS4_000008_cat_J9wzev494_k_000105_order_ori.wav',
    gt: 'assets/audio_vs/0LcRpzwseS4_000008_cat_J9wzev494_k_000105_Ground%20Truth.wav',
    outputs: [
      { name: 'QuarkAudio-Edit',   path: 'assets/audio_vs/0LcRpzwseS4_000008_cat_J9wzev494_k_000105_our_QuarkAudio-Edit.wav', ours: true },
      { name: 'MMEdit',            path: 'assets/audio_vs/0LcRpzwseS4_000008_cat_J9wzev494_k_000105_MMedit.wav' },
      { name: 'SmartDJ',           path: 'assets/audio_vs/0LcRpzwseS4_000008_cat_J9wzev494_k_000105_order_smartdj.wav' },
    ],
  },
];

/* ---------- Failure Cases & Limitations ----------
   Organized into four diagnostic categories aligned with the pipeline stages.
   Each case documents:
     - category:    which pipeline stage is at fault
     - title:       short human-readable label
     - caption:     source-audio content description (SAO-Instruct style)
     - instruction: the free-form instruction we gave the model
     - src / edited: source & failed-output audio paths
     - expected:    what a correct edit would have produced
     - observed:    what the model actually produced (the failure symptom)
     - diagnosis:   root cause along the CoT-RAG-MMDiT-GRPO pipeline
     - mitigation:  concrete future-work direction tied to the roadmap
------------------------------------------------------------ */
const FAILURE_CASES = [
  // ---------- Category 1: Ambiguous phrasing (CoT Planner) ----------
  {
    category: 'cot',
    categoryLabel: 'Ambiguous Phrasing',
    roadmapRef: 'R1',
    title: 'Negated vs. removal phrasing diverge',
    caption: 'An alarm beeps while a woman speaks.',
    instruction: 'The alarm should be silent!',
    src:    'assets/smartdj/whole_pipeline/badcase/001_ori.wav',
    edited: 'assets/smartdj/whole_pipeline/badcase/001_failed_output.wav',
    expected: 'Planner emits [Remove alarm] — identical to "remove the alarm".',
    observed: 'Planner emits [Loud alarm −40 dB] instead of a clean removal, leaving faint residual beeps audible under the speech.',
    diagnosis: 'The RAG retriever returns loudness-reduction exemplars when the instruction phrasing uses "silent" rather than "remove". Top-3 exemplars contain no removal template, so the CoT falls back to an attenuation plan.',
    mitigation: 'R1 · Planner robustness — augment with paraphrase-invariance training so "silent", "mute", and "remove" map to the same atomic plan when the target is a discrete event.',
  },


  // ---------- Category 2: Long-tail retrieval miss (RAG Index) ----------
  {
    category: 'rag',
    categoryLabel: 'Long-tail Retrieval Miss',
    roadmapRef: 'R2',
    title: 'Rare instrument not in RAG index',
    caption: 'A guitar strumming outdoors.',
    instruction: 'Add a didgeridoo playing a low drone in the background.',
    src:    'assets/smartdj/whole_pipeline/badcase/002_ori.wav',
    edited: 'assets/smartdj/whole_pipeline/badcase/002_failed_output.wav',
    expected: 'Added didgeridoo-characteristic rumble with circular-breathing pulses.',
    observed: 'Model produces a generic low-frequency drone that lacks the characteristic buzzing overtones and circular-breathing pattern of a real didgeridoo.',
    diagnosis: 'Only 7 didgeridoo clips exist in the current 510K-entry RAG index, and none among top-3 retrieved. The MMDiT editor falls back to a generic "low drone" prior learned from general AudioSet data.',
    mitigation: 'R2 · Long-tail coverage — extend the RAG index with FSD50K + Clotho-Detail, and switch to hybrid dense + BM25 retrieval so that rare lexical terms like "didgeridoo" are not washed out by embedding similarity.',
  },


  // ---------- Category 3: Unnatural overlay (MMDiT Editor) ----------
  {
    category: 'blend',
    categoryLabel: 'Unnatural Overlay',
    roadmapRef: 'R4',
    title: 'Tunnel echo lacks spatial coherence',
    caption: 'A vehicle engine starting up then running idle.',
    instruction: 'Add the echo of a tunnel.',
    src:    'assets/smartdj/whole_pipeline/badcase/003_ori.wav',
    edited: 'assets/smartdj/whole_pipeline/badcase/003_failed_output.wav',
    expected: 'The engine sound gains natural tunnel reverberation with consistent early reflections, coloration from parallel-wall modes, and a decay tail matching a concrete enclosure.',
    observed: 'A generic reverb tail is appended that sounds spatially disconnected from the engine — the direct signal remains dry while the echo appears as a separate layer, lacking the characteristic frequency-dependent coloration of a real tunnel.',
    diagnosis: 'The model treats "add echo" as an event-addition operation rather than a scene-wide acoustic transformation. Without an explicit room-impulse-response prior, the MMDiT editor cannot synthesize physically plausible reverberation that is coherent with the source signal.',
    mitigation: 'R4 · Natural blending — condition MMDiT on a scene embedding (RT60 + wall-reflection pattern + band-energy profile) extracted from the source, and add a reverberation-coherence reward in Stage-2 GRPO to enforce spatial consistency between direct and reflected components.',
  },

];

