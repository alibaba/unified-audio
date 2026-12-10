/* ============================================================
   QuarkAudio-Edit Demo Page · Interaction Logic
   ============================================================ */

(function () {
  'use strict';

  document.addEventListener('DOMContentLoaded', function () {
    renderFailureCases();
    bindPanelButtons('#more-audio [data-tab]');
    bindPanelButtons('#tab-speech [data-language]');
    bindCopyButton('copy-citation', () => document.getElementById('bibtex').textContent);
    bindCopyButton('copy-example', button => button.dataset.url);
    enforceSingleAudioPlayback();
  });

  function renderFailureCases() {
    const list = document.getElementById('failure-list');
    if (!list || typeof FAILURE_CASES === 'undefined') return;

    // Group by category, preserving declaration order
    const groups = [];
    const groupIndex = {};
    FAILURE_CASES.forEach(function (item) {
      if (!(item.category in groupIndex)) {
        groupIndex[item.category] = groups.length;
        groups.push({
          category: item.category,
          label: item.categoryLabel,
          items: [],
        });
      }
      groups[groupIndex[item.category]].items.push(item);
    });

    list.innerHTML = groups.map(function (group) {
      const cardsHtml = group.items.map(function (c) {
        return `
          <div class="failure-card">
            <div class="failure-card-head">
              <span class="failure-cat failure-cat-${escapeHtml(c.category)}">
                ${escapeHtml(c.categoryLabel)}
              </span>
              <span class="failure-roadmap">${escapeHtml(c.roadmapRef)}</span>
              <h4 class="failure-title">${escapeHtml(c.title)}</h4>
            </div>

            <div class="failure-caption">
              <span class="cap-label">Caption:</span>
              <span class="cap-text">${escapeHtml(c.caption)}</span>
            </div>
            <div class="failure-instruction">
              <span class="ins-label">Instruction:</span>
              <span class="ins-text">&ldquo;${escapeHtml(c.instruction)}&rdquo;</span>
            </div>

            <div class="failure-audio-row">
              <div class="audio-slot">
                <div class="slot-label src">
                  <i class="bi bi-music-note"></i> Source
                </div>
                <audio controls preload="none" aria-label="Source audio: ${escapeHtml(c.title)}">
                  <source src="${c.src}" type="audio/wav" />
                </audio>
              </div>
              <div class="audio-slot">
                <div class="slot-label failed">
                  <i class="bi bi-exclamation-triangle"></i> Failed Output
                </div>
                <audio controls preload="none" aria-label="Failed output: ${escapeHtml(c.title)}">
                  <source src="${c.edited}" type="audio/wav" />
                </audio>
              </div>
            </div>

            <dl class="failure-diag">
              <dt><i class="bi bi-bullseye"></i> Expected</dt>
              <dd>${escapeHtml(c.expected)}</dd>
              <dt><i class="bi bi-eye"></i> Observed</dt>
              <dd>${escapeHtml(c.observed)}</dd>
              <dt><i class="bi bi-stethoscope"></i> Possible cause</dt>
              <dd>${escapeHtml(c.diagnosis)}</dd>
              <dt><i class="bi bi-tools"></i> Mitigation</dt>
              <dd>${escapeHtml(c.mitigation)}</dd>
            </dl>
          </div>
        `;
      }).join('');

      return `
        <div class="failure-group" data-category="${escapeHtml(group.category)}">
          <h3 class="failure-group-title">
            <span class="fg-bar fg-bar-${escapeHtml(group.category)}"></span>
            ${escapeHtml(group.label)}
            <span class="fg-count">${group.items.length} case${group.items.length > 1 ? 's' : ''}</span>
          </h3>
          <div class="failure-group-body">
            ${cardsHtml}
          </div>
        </div>
      `;
    }).join('');
  }

  function bindPanelButtons(selector) {
    const buttons = document.querySelectorAll(selector);
    buttons.forEach(button => button.addEventListener('click', () => {
      buttons.forEach(candidate => {
        const selected = candidate === button;
        const panel = document.getElementById(candidate.getAttribute('aria-controls'));
        candidate.setAttribute('aria-pressed', String(selected));
        candidate.classList.toggle('active', selected);
        panel.hidden = !selected;
        panel.classList.toggle('active', selected);
        if (!selected) panel.querySelectorAll('audio').forEach(audio => audio.pause());
      });
    }));
  }

  /* ---------- Enforce Single Audio Playback ----------
     Pause all other audios when one starts playing.
  ------------------------------------------------------ */
  function enforceSingleAudioPlayback() {
    document.addEventListener('play', function (e) {
      const current = e.target;
      if (current.tagName !== 'AUDIO') return;
      document.querySelectorAll('audio').forEach(function (a) {
        if (a !== current) a.pause();
      });
    }, true);
  }

  /* ---------- Utility Helpers ---------- */
  function escapeHtml(str) {
    if (str === null || str === undefined) return '';
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  /* ---------- Image error handler (exposed globally) ----------
     When a figure fails to load, replace the <img> with a clearly-labeled
     placeholder that tells the reviewer which figure is missing and where
     to drop the file. This is intentionally *not* a silent hide. */
  window.handleImageError = function (imgEl, figureTitle) {
    if (!imgEl || imgEl.dataset.fallbackApplied === '1') return;
    imgEl.dataset.fallbackApplied = '1';

    const expectedPath = imgEl.getAttribute('src') || '';
    const fallback = document.createElement('div');
    fallback.className = 'figure-fallback';
    fallback.innerHTML =
      '<i class="bi bi-image fallback-icon"></i>' +
      '<div class="fallback-title">' + escapeHtml(figureTitle || 'Figure') + '</div>' +
      '<div class="fallback-hint">Expected asset: ' + escapeHtml(expectedPath) + '</div>';

    if (imgEl.parentNode) {
      imgEl.parentNode.replaceChild(fallback, imgEl);
    }
  };

  function bindCopyButton(id, getValue) {
    const button = document.getElementById(id);
    const label = button.textContent;
    let reset;
    button.addEventListener('click', async () => {
      const value = getValue(button);
      try {
        await navigator.clipboard.writeText(value);
        button.textContent = 'Copied';
      } catch {
        const field = document.createElement('textarea');
        field.value = value;
        field.style.position = 'fixed';
        field.style.opacity = '0';
        document.body.append(field);
        field.select();
        let copied = false;
        try {
          copied = document.execCommand('copy');
        } catch {
          // The browser may block clipboard access.
        } finally {
          field.remove();
          button.focus();
        }
        button.textContent = copied ? 'Copied' : 'Copy unavailable';
      }
      clearTimeout(reset);
      reset = setTimeout(() => { button.textContent = label; }, 1800);
    });
  }
})();
