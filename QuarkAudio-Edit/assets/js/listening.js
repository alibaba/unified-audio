/* Synchronized comparison of the recordings listed in data.js. */
(() => {
  'use strict';

  const byId = id => document.getElementById(id);
  const desk = byId('listening-desk');
  const player = byId('compare-player');
  const position = byId('compare-position');
  const output = byId('compare-output');
  const mobileExample = byId('mobile-example');
  const status = byId('listening-status');
  const primaryName = 'QuarkAudio-Edit';
  const waveforms = new Map();
  const trackElements = Object.fromEntries(
    [...desk.querySelectorAll('[data-track]')].map(row => {
      return [row.dataset.track, {
        row,
        play: row.querySelector('.track-play'),
        name: row.querySelector('.track-name'),
        canvas: row.querySelector('canvas'),
        duration: row.querySelector('.track-duration'),
      }];
    }),
  );

  const groups = [
    {
      name: 'Multi-step edits',
      open: true,
      examples: COMPLEX_DEMOS.map(example => ({
        ...example,
        id: example.title.toLowerCase().replaceAll(' ', '-'),
        category: 'Multi-step editing',
        variants: [
          { name: primaryName, path: example.edited },
          ...example.baselines.map(baseline => ({ name: baseline.name, path: baseline.audio })),
        ],
      })),
    },
    {
      name: 'Atomic edits',
      open: false,
      examples: BASELINE_DEMOS.map(example => ({
        ...example,
        id: 'atomic-' + example.op,
        category: 'Atomic editing',
        variants: [
          ...example.outputs,
          ...(example.gt ? [{ name: 'Ground truth', path: example.gt }] : []),
        ],
      })),
    },
  ];

  let example;
  let tracks;
  let activeTrack;
  let mediaUrl;
  let pendingSeek;
  let cursor = 0;
  let waveformRequest;
  let audioContext;
  let animationFrame;
  let playRequest = 0;

  const clock = seconds => {
    const tenths = Math.floor(seconds * 10 + 1e-6);
    const minutes = Math.floor(tenths / 600);
    const wholeSeconds = String(Math.floor(tenths / 10) % 60).padStart(2, '0');
    return `${minutes}:${wholeSeconds}.${tenths % 10}`;
  };

  function makeTrack(name, path) {
    const waveform = waveforms.get(path);
    return { name, path, waveform, duration: waveform?.duration || 0, ready: false };
  }

  function unloadPlayer() {
    player.pause();
    player.removeAttribute('src');
    player.load();
    if (mediaUrl) URL.revokeObjectURL(mediaUrl);
    mediaUrl = undefined;
    playRequest += 1;
    activeTrack = undefined;
    pendingSeek = undefined;
  }

  function changeExample(selected) {
    if (selected === example) return;
    unloadPlayer();
    cursor = 0;
    example = selected;
    byId('sample-category').textContent = selected.category;
    byId('sample-title').textContent = selected.title;
    byId('sample-instruction').textContent = selected.instruction;
    status.textContent = '';

    const shareUrl = new URL(location.href);
    shareUrl.searchParams.set('example', selected.id);
    shareUrl.hash = 'demos';
    byId('copy-example').dataset.url = shareUrl.href;
    mobileExample.value = selected.id;
    document.querySelectorAll('.sample-button').forEach(button => {
      button.setAttribute('aria-pressed', String(button.dataset.example === selected.id));
    });

    output.replaceChildren(...selected.variants.map(variant => new Option(variant.name, variant.path)));
    const plan = byId('sample-plan');
    plan.hidden = !selected.plan;
    plan.open = false;
    byId('plan-steps').replaceChildren(...(selected.plan || []).map(step => {
      const item = document.createElement('li');
      const label = document.createElement('strong');
      label.textContent = step.op === 'loud' ? 'Loudness' : step.op[0].toUpperCase() + step.op.slice(1);
      item.append(label, ' ', step.text);
      return item;
    }));
    byId('plan-notes').textContent = selected.cot || '';

    tracks = {
      source: makeTrack('Source audio', selected.src),
      output: makeTrack(selected.variants[0].name, selected.variants[0].path),
    };
    refreshWaveforms();
  }

  function renderExamples() {
    const requestedId = new URL(location.href).searchParams.get('example');
    const examples = groups.flatMap(group => group.examples);
    const requested = examples.find(item => item.id === requestedId);
    for (const group of groups) {
      const list = document.createElement('details');
      list.className = 'sample-group';
      list.open = requested ? group.examples.includes(requested) : group.open;
      const options = document.createElement('optgroup');
      options.label = group.name;
      const summary = document.createElement('summary');
      const count = document.createElement('span');
      count.textContent = String(group.examples.length);
      summary.append(group.name, count);
      list.append(summary);

      for (const item of group.examples) {
        options.append(new Option(item.title, item.id));
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'sample-button';
        button.dataset.example = item.id;
        button.textContent = item.title;
        button.addEventListener('click', () => changeExample(item));
        list.append(button);
      }
      byId('sample-list').append(list);
      mobileExample.append(options);
    }
    mobileExample.addEventListener('change', () => changeExample(examples.find(item => item.id === mobileExample.value)));
    changeExample(requested || groups[0].examples[0]);
  }

  function timelineDuration() {
    return Math.max(tracks.source.duration, tracks.output.duration);
  }

  function render() {
    const playing = !player.paused && !player.ended;
    for (const [key, elements] of Object.entries(trackElements)) {
      const track = tracks[key];
      const thisTrackPlaying = playing && key === activeTrack;
      elements.row.classList.toggle('is-playing', thisTrackPlaying);
      elements.name.textContent = track.name;
      elements.play.disabled = !track.ready;
      elements.play.setAttribute('aria-label', `${thisTrackPlaying ? 'Pause' : 'Play'} ${track.name}`);
      elements.play.firstElementChild.textContent = thisTrackPlaying ? '❚❚' : '▶';
      elements.duration.textContent = track.duration ? clock(track.duration) : '—';
    }

    const duration = timelineDuration();
    position.disabled = duration === 0;
    // Round up the range extent so keyboard users can reach a fractional endpoint.
    position.max = String(Math.ceil(duration * 10) / 10);
    byId('timeline-end').textContent = clock(duration);
    renderCursor();
  }

  function renderCursor() {
    const duration = timelineDuration();
    const label = clock(cursor);
    if (byId('position-clock').textContent !== label) byId('position-clock').textContent = label;
    const accessiblePosition = `${label} of ${clock(duration)}`;
    if (position.getAttribute('aria-valuetext') !== accessiblePosition) {
      position.value = String(cursor);
      position.setAttribute('aria-valuetext', accessiblePosition);
    }
    for (const [key, elements] of Object.entries(trackElements)) {
      drawWaveform(elements.canvas, tracks[key], duration, elements.row.classList.contains('is-playing'), key === 'source');
    }
  }

  function drawWaveform(canvas, track, duration, playing, isSource) {
    const bounds = canvas.getBoundingClientRect();
    const scale = window.devicePixelRatio || 1;
    const width = Math.round(bounds.width * scale);
    const height = Math.round(bounds.height * scale);
    if (!width || !height) return;
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
    const context = canvas.getContext('2d');
    if (!context) return;

    context.clearRect(0, 0, width, height);
    context.fillStyle = '#344157';
    context.fillRect(0, height / 2, width, scale);
    if (!duration) return;

    if (track.waveform) {
      const { peaks } = track.waveform;
      const stride = width * track.duration / duration / peaks.length;
      for (let i = 0; i < peaks.length; i += 1) {
        const amplitude = Math.max(scale, peaks[i] * height * 0.9);
        const elapsed = i * track.duration / peaks.length < cursor;
        context.fillStyle = isSource
          ? (elapsed ? '#b5c9e7' : '#6984a7')
          : (elapsed ? '#dbffe8' : '#6dc5a2');
        context.fillRect(i * stride, (height - amplitude) / 2, Math.max(scale, stride * 0.63), amplitude);
      }
    }
    context.fillStyle = playing ? '#e9fff0' : '#93a3ba';
    const marker = Math.min(width - scale, width * cursor / duration);
    context.fillRect(marker, 0, scale, height);
  }

  async function decodeWaveform(blob) {
    const Context = window.AudioContext || window.webkitAudioContext;
    if (!Context) return undefined;
    audioContext ??= new Context();
    const buffer = await audioContext.decodeAudioData(await blob.arrayBuffer());
    const peaks = new Float32Array(144);
    for (let channel = 0; channel < buffer.numberOfChannels; channel += 1) {
      const samples = buffer.getChannelData(channel);
      for (let i = 0; i < samples.length; i += 1) {
        const bin = Math.floor(i * peaks.length / samples.length);
        peaks[bin] = Math.max(peaks[bin], Math.abs(samples[i]));
      }
    }
    return { peaks, duration: buffer.duration };
  }

  async function prepareTrack(track, signal) {
    try {
      if (!track.blob) {
        const response = await fetch(track.path, { signal });
        if (!response.ok) throw new Error(`Audio request failed: ${response.status}`);
        track.blob = await response.blob();
      }
      if (signal.aborted) return;
      track.ready = true;
      render();
      if (track.waveform) return;

      const waveform = await decodeWaveform(track.blob);
      if (!waveform) return;
      waveforms.set(track.path, waveform);
      if (signal.aborted) return;
      track.waveform = waveform;
      track.duration ||= waveform.duration;
      render();
    } catch {
      if (signal.aborted) return;
      // If a fetch fails, leave native playback available as a fallback.
      track.ready = true;
      render();
    }
  }

  function refreshWaveforms() {
    waveformRequest?.abort();
    waveformRequest = new AbortController();
    const { signal } = waveformRequest;
    render();
    for (const track of Object.values(tracks)) {
      void prepareTrack(track, signal);
    }
  }

  function seek(seconds) {
    cursor = Math.max(0, Math.min(seconds, timelineDuration()));
    if (activeTrack) {
      const target = Math.min(cursor, tracks[activeTrack].duration || cursor);
      if (player.readyState === HTMLMediaElement.HAVE_NOTHING) pendingSeek = target;
      else player.currentTime = target;
    }
    // Keep the shared cursor at the requested position while comparing unequal lengths.
    render();
  }

  async function playTrack(key) {
    const track = tracks[key];
    status.textContent = '';
    if (!player.paused && !player.seeking) cursor = player.currentTime;
    if (activeTrack !== key) {
      unloadPlayer();
      // Blob URLs can seek even when a static preview server ignores byte ranges.
      mediaUrl = track.blob ? URL.createObjectURL(track.blob) : undefined;
      player.src = mediaUrl || track.path;
      player.load();
      activeTrack = key;
    }
    const request = ++playRequest;
    // A shorter comparison clip starts from its beginning if the cursor is beyond its end.
    if (track.duration && cursor >= track.duration) cursor = 0;
    if (player.readyState === HTMLMediaElement.HAVE_NOTHING) pendingSeek = cursor;
    else player.currentTime = cursor;
    render();
    try {
      await player.play();
    } catch (error) {
      if (request === playRequest && error.name !== 'AbortError') {
        status.textContent = `Could not play ${track.name}. Try again or select another output.`;
        render();
      }
    }
  }

  for (const [key, elements] of Object.entries(trackElements)) {
    elements.play.addEventListener('click', () => {
      if (activeTrack === key && !player.paused) player.pause();
      else void playTrack(key);
    });
    elements.canvas.addEventListener('click', event => {
      const bounds = elements.canvas.getBoundingClientRect();
      seek((event.clientX - bounds.left) / bounds.width * timelineDuration());
    });
  }

  output.addEventListener('change', () => {
    if (activeTrack === 'output') {
      if (!player.paused && !player.seeking) cursor = player.currentTime;
      unloadPlayer();
    }
    tracks.output = makeTrack(output.selectedOptions[0].textContent, output.value);
    status.textContent = '';
    refreshWaveforms();
  });
  position.addEventListener('input', () => seek(Number(position.value)));

  function tick() {
    if (player.paused || player.ended) return;
    if (!player.seeking) {
      cursor = player.currentTime;
      renderCursor();
    }
    animationFrame = requestAnimationFrame(tick);
  }
  player.addEventListener('playing', () => {
    cancelAnimationFrame(animationFrame);
    render();
    tick();
  });
  for (const event of ['pause', 'ended']) {
    player.addEventListener(event, () => {
      cancelAnimationFrame(animationFrame);
      if (event === 'ended' && player.ended) cursor = player.currentTime;
      render();
    });
  }
  player.addEventListener('loadedmetadata', () => {
    if (!activeTrack || !Number.isFinite(player.duration)) return;
    const track = tracks[activeTrack];
    track.duration = player.duration;
    if (pendingSeek !== undefined) {
      cursor = pendingSeek < track.duration ? pendingSeek : 0;
      pendingSeek = undefined;
      if (cursor) player.currentTime = cursor;
    }
    render();
  });
  player.addEventListener('error', () => {
    if (activeTrack) status.textContent = `Could not load ${tracks[activeTrack].name}.`;
  });

  desk.hidden = false;
  renderExamples();
  if (typeof ResizeObserver !== 'undefined') {
    const observer = new ResizeObserver(render);
    Object.values(trackElements).forEach(({ canvas }) => observer.observe(canvas));
  } else {
    window.addEventListener('resize', render);
  }
})();
