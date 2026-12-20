const audio = document.getElementById('original-audio');
const status = document.getElementById('playback-status');
const rows = [...document.querySelectorAll('.section-row')];
let end = null;
let requestNumber = 0;
let activeIndex = -1;

function highlight(time) {
  const previous = rows.find(row => row.classList.contains('is-playing'));
  for (const row of rows) {
    row.classList.toggle('is-playing', time >= Number(row.dataset.start) && time < Number(row.dataset.end));
  }
  const current = rows.findIndex(row => time >= Number(row.dataset.start) && time < Number(row.dataset.end));
  if (current >= 0) {
    activeIndex = current;
    const row = rows[current];
    if (row !== previous && !row.hidden) {
      row.scrollIntoView({behavior: 'smooth', block: 'center'});
    }
  }
}

async function playSection(button) {
  const currentRequest = ++requestNumber;
  audio.pause();
  end = Number(button.dataset.end);
  status.textContent = window.uiText("正在加载原音…");
  try {
    if (audio.readyState < 1) {
      await new Promise((resolve, reject) => {
        const timeout = setTimeout(() => finish(new Error('timeout')), 15000);
        function finish(error) {
          clearTimeout(timeout);
          audio.removeEventListener('loadedmetadata', loaded);
          audio.removeEventListener('error', failed);
          if (error) reject(error);
          else resolve();
        }
        const loaded = () => finish();
        const failed = () => finish(new Error('audio'));
        audio.addEventListener('loadedmetadata', loaded, {once: true});
        audio.addEventListener('error', failed, {once: true});
        if (audio.networkState === HTMLMediaElement.NETWORK_EMPTY) audio.load();
      });
    }
    if (currentRequest !== requestNumber) return;
    audio.currentTime = Number(button.dataset.start);
    highlight(audio.currentTime);
    await audio.play();
    status.textContent = window.uiText("正在播放原始录音");
  } catch {
    if (currentRequest === requestNumber) status.textContent = window.uiText("音频播放失败，请重试。");
  }
}

for (const button of document.querySelectorAll('.segment')) {
  button.addEventListener('click', () => playSection(button));
}
audio.addEventListener('timeupdate', () => {
  highlight(audio.currentTime);
  if (end !== null && audio.currentTime >= end) {
    audio.pause();
    end = null;
    status.textContent = window.uiText("片段播放结束");
  }
});
audio.addEventListener('seeking', () => {
  if (end !== null && audio.currentTime > end) end = null;
  highlight(audio.currentTime);
});
// Bottom player. All controls share the original-audio element.
const togglePlay = document.getElementById('toggle-play');
const seek = document.getElementById('waveform-seek');
const canvas = document.getElementById('waveform');
const waveform = JSON.parse(document.getElementById('waveform-data').textContent);
const peaks = waveform ? waveform.peaks.match(/.{2}/g)?.map(value => parseInt(value, 16) / 255) || [] : [];
function clock(seconds) {
  seconds = Math.max(0, Math.floor(seconds || 0));
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
}
function drawPlayer() {
  const duration = audio.duration || Number(seek.max);
  seek.value = audio.currentTime;
  document.getElementById('playback-time').textContent = `${clock(audio.currentTime)} / ${clock(duration)}`;
  const bounds = canvas.getBoundingClientRect();
  canvas.width = Math.round(bounds.width * devicePixelRatio);
  canvas.height = Math.round(bounds.height * devicePixelRatio);
  const ctx = canvas.getContext('2d');
  const progress = audio.currentTime / duration;
  const styles = getComputedStyle(canvas);
  const bars = Math.max(1, Math.floor(bounds.width / 3));
  for (let index = 0; index < bars; index++) {
    const left = Math.floor(index * peaks.length / bars);
    const right = Math.max(left + 1, Math.floor((index + 1) * peaks.length / bars));
    let peak = 0;
    for (let offset = left; offset < right; offset++) peak = Math.max(peak, peaks[offset] || 0);
    const height = Math.max(2, peak * canvas.height);
    ctx.fillStyle = styles.getPropertyValue(index / bars <= progress ? '--accent' : '--muted');
    ctx.fillRect(index * canvas.width / bars, (canvas.height - height) / 2,
                 Math.max(1, canvas.width / bars - devicePixelRatio), height);
  }
  ctx.fillStyle = styles.getPropertyValue('--accent');
  ctx.fillRect(progress * canvas.width, 0, 2 * devicePixelRatio, canvas.height);
}
async function resumeOriginal() {
  end = null;
  ++requestNumber;
  try { await audio.play(); }
  catch { status.textContent = window.uiText("音频播放失败，请重试。"); }
}
togglePlay.addEventListener('click', () => {
  if (audio.paused) resumeOriginal();
  else { ++requestNumber; audio.pause(); }
});
for (const event of ['play', 'pause', 'ended']) audio.addEventListener(event, () => {
  togglePlay.textContent = audio.paused ? window.uiText("播放") : window.uiText("暂停");
  togglePlay.setAttribute('aria-label', audio.paused ? window.uiText("播放原始录音") : window.uiText("暂停原始录音"));
  status.textContent = audio.paused ? window.uiText("已暂停") : window.uiText("正在播放原始录音");
});
seek.addEventListener('input', () => {
  end = null;
  ++requestNumber;
  audio.currentTime = Number(seek.value);
  highlight(audio.currentTime);
  drawPlayer();
});
for (const button of document.querySelectorAll('[data-speed]')) {
  button.addEventListener('click', () => { audio.playbackRate = Number(button.dataset.speed); });
}
audio.addEventListener('ratechange', () => {
  for (const button of document.querySelectorAll('[data-speed]')) {
    button.setAttribute('aria-pressed', String(Number(button.dataset.speed) === audio.playbackRate));
  }
});
for (const [id, direction] of [['previous-section', -1], ['next-section', 1]]) {
  const button = document.getElementById(id);
  button.disabled = rows.length === 0;
  button.addEventListener('click', () => {
    const visible = rows.filter(row => !row.hidden);
    if (!visible.length) return;
    const current = visible.indexOf(rows[activeIndex]);
    const index = current < 0 ? 0 : Math.max(0, Math.min(visible.length - 1, current + direction));
    audio.currentTime = Number(visible[index].dataset.start);
    highlight(audio.currentTime);
    resumeOriginal();
  });
}
for (const event of ['timeupdate', 'loadedmetadata', 'seeking']) audio.addEventListener(event, drawPlayer);
new ResizeObserver(drawPlayer).observe(canvas);
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', drawPlayer);

document.getElementById('segment-filter').addEventListener('change', event => {
  const value = event.target.value;
  for (const row of rows) {
    row.hidden = !(value === 'all' || (value === 'review' ? row.dataset.review === 'yes' : row.dataset.person === value));
  }
  const count = rows.filter(row => !row.hidden).length;
  document.getElementById('empty-filter').hidden = count > 0;
  document.getElementById('filter-status').textContent = window.uiText("显示 {value0} 段", {value0: count});
});

for (const input of document.querySelectorAll('.person-search')) {
  const picker = document.getElementById(input.dataset.picker);
  const options = [...picker.options].map(option => option.cloneNode(true));
  input.addEventListener('input', () => {
    const query = input.value.trim().toLocaleLowerCase();
    picker.replaceChildren(...options.filter(option => !option.value ||
      option.textContent.toLocaleLowerCase().includes(query)).map(option => option.cloneNode(true)));
  });
}

for (const button of document.querySelectorAll('.review-speaker')) {
  button.addEventListener('click', () => {
    const card = document.getElementById(button.dataset.speaker);
    card.closest('details.evidence').open = true;
    card.scrollIntoView({behavior: 'smooth', block: 'start'});
    card.querySelector('button, input').focus({preventScroll: true});
  });
}

for (const button of document.querySelectorAll('.segment-reassign')) {
  button.addEventListener('click', () => {
    const form = document.getElementById('segment-decision-form');
    form.reset();
    form.querySelector('.person-search').dispatchEvent(new Event('input'));
    form.setAttribute('action', button.dataset.action);
    document.getElementById('segment-current-speaker').textContent = button.dataset.speaker;
    document.getElementById('segment-dialog').showModal();
  });
}

for (const button of document.querySelectorAll('.filter-person')) {
  button.addEventListener('click', () => {
    const filter = document.getElementById('segment-filter');
    filter.value = button.dataset.person;
    filter.dispatchEvent(new Event('change'));
  });
}

for (const row of document.querySelectorAll('.person-row[data-person]')) {
  row.addEventListener('click', event => {
    if (!event.target.closest('button, details, input, select, textarea, a')) {
      row.querySelector('.filter-person').click();
    }
  });
}
