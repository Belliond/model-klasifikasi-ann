/* ==========================================================================
   Navigasi dek presentasi.
   - Panggung 1600x900 diskalakan agar selalu pas di layar apa pun.
   - Tombol: <- -> spasi PageUp/PageDown Home End, F layar penuh, O/Esc ringkasan.
   ========================================================================== */
(function () {
  'use strict';

  var STAGE_W = 1600;
  var STAGE_H = 900;

  /* ?static=1 -> tanpa animasi masuk (untuk ekspor gambar/PDF) */
  if (/[?&]static\b/.test(location.search)) document.documentElement.classList.add('static');

  var screenEl = document.getElementById('screen');
  var slides = Array.prototype.slice.call(document.querySelectorAll('.slide'));
  var counter = document.getElementById('counter');
  var chapterBadge = document.getElementById('chapter');
  var chapterName = document.getElementById('chapterName');
  var bar = document.querySelector('#progress .bar');
  var overview = document.getElementById('overview');
  var ovGrid = document.getElementById('ovGrid');
  var hint = document.getElementById('hint');
  var notes = document.getElementById('notes');
  var notesTitle = document.getElementById('notesTitle');
  var notesBody = document.getElementById('notesBody');
  var notesDur = document.getElementById('notesDur');
  var notesNum = document.getElementById('notesNum');
  var btnNotes = document.getElementById('btnNotes');

  var i = 0;

  /* ---------- catatan narasi per slide (diisi dari data-notes) ---------- */
  var NOTES = slides.map(function (sl) {
    return {
      title: sl.dataset.title || '',
      body: sl.dataset.notes || '',
      dur: sl.dataset.dur || ''
    };
  });

  function renderNotes() {
    var n = NOTES[i];
    notesTitle.textContent = n.title;
    notesBody.innerHTML = n.body;
    notesDur.textContent = n.dur ? '≈ ' + n.dur : '';
    notesNum.textContent = 'Slide ' + (i + 1) + ' / ' + slides.length;
  }

  function toggleNotes(on) {
    var next = on === undefined ? !notes.classList.contains('on') : on;
    notes.classList.toggle('on', next);
    document.body.classList.toggle('notes-open', next);
    btnNotes.setAttribute('aria-pressed', next ? 'true' : 'false');
    if (next) renderNotes();
  }
  window.toggleNotes = toggleNotes;

  /* ---------- skala panggung ---------- */
  /* Area wajah: strip kosong di kanan layar. faceWant = keinginan pengguna,
     body.face baru aktif kalau lebar layar memang cukup. */
  var BAND_RATIO = 0.22;
  var BAND_MIN_W = 1100;
  var faceWant = false;
  var btnFace = document.getElementById('btnFace');

  function fit() {
    var band = (faceWant && window.innerWidth >= BAND_MIN_W)
      ? Math.round(window.innerWidth * BAND_RATIO) : 0;
    document.body.classList.toggle('face', band > 0);
    document.documentElement.style.setProperty('--band', band + 'px');
    var s = Math.min((window.innerWidth - band) / STAGE_W, window.innerHeight / STAGE_H);
    screenEl.style.setProperty('--s', s);
  }

  function toggleFace(on) {
    faceWant = on === undefined ? !faceWant : on;
    btnFace.setAttribute('aria-pressed', faceWant ? 'true' : 'false');
    fit();
  }
  window.toggleFace = toggleFace;
  window.addEventListener('resize', fit);
  fit();

  /* ---------- nomor animasi berurutan per slide ---------- */
  slides.forEach(function (sl) {
    sl.querySelectorAll('[data-anim]').forEach(function (el, k) {
      el.style.setProperty('--i', k);
    });
  });

  /* ---------- ringkasan ---------- */
  slides.forEach(function (sl, k) {
    var b = document.createElement('button');
    b.className = 'ov';
    b.type = 'button';
    b.innerHTML =
      '<span class="n">' + String(k + 1).padStart(2, '0') + '</span>' +
      '<span class="t">' + (sl.dataset.title || '') + '</span>' +
      '<span class="c">Bab ' + (sl.dataset.chapter || '-') + '</span>';
    b.addEventListener('click', function () { toggleOverview(false); go(k); });
    ovGrid.appendChild(b);
  });

  function toggleOverview(on) {
    var next = on === undefined ? !overview.classList.contains('on') : on;
    overview.classList.toggle('on', next);
    if (next) {
      var active = ovGrid.children[i];
      if (active) active.focus({ preventScroll: false });
    }
  }
  window.toggleOverview = toggleOverview;

  /* ---------- pindah slide ---------- */
  function go(n) {
    n = Math.max(0, Math.min(slides.length - 1, n));
    if (n === i && slides[i].classList.contains('is-active')) return;
    if (slides[i]) slides[i].classList.remove('is-active');
    i = n;
    slides[i].classList.add('is-active');

    counter.textContent = String(i + 1).padStart(2, '0') + ' / ' + String(slides.length).padStart(2, '0');
    chapterBadge.textContent = 'Bab ' + (slides[i].dataset.chapter || '-');
    chapterName.textContent = slides[i].dataset.chapterName || '';
    bar.style.width = ((i + 1) / slides.length * 100) + '%';

    if (location.hash !== '#s' + (i + 1)) {
      history.replaceState(null, '', '#s' + (i + 1));
    }
    document.title = (i + 1) + '. ' + (slides[i].dataset.title || '') + ' — Tubes AI Dimar Famiglia';

    if (notes.classList.contains('on')) renderNotes();
  }
  window.goSlide = go;

  function next() { go(i + 1); }
  function prev() { go(i - 1); }

  /* ---------- papan tombol ---------- */
  document.addEventListener('keydown', function (e) {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    switch (e.key) {
      case 'ArrowRight': case 'ArrowDown': case ' ': case 'PageDown': case 'Enter':
        e.preventDefault(); next(); break;
      case 'ArrowLeft': case 'ArrowUp': case 'PageUp':
        e.preventDefault(); prev(); break;
      case 'Home': e.preventDefault(); go(0); break;
      case 'End': e.preventDefault(); go(slides.length - 1); break;
      case 'f': case 'F': e.preventDefault(); fullscreen(); break;
      case 'o': case 'O': e.preventDefault(); toggleOverview(); break;
      case 'n': case 'N': e.preventDefault(); toggleNotes(); break;
      case 'c': case 'C': e.preventDefault(); toggleFace(); break;
      case 'Escape':
        if (overview.classList.contains('on')) { e.preventDefault(); toggleOverview(false); }
        else if (notes.classList.contains('on')) { e.preventDefault(); toggleNotes(false); }
        break;
    }
    hint.classList.add('off');
  });

  /* ---------- geser (sentuh) ---------- */
  var tx = 0, ty = 0;
  document.addEventListener('touchstart', function (e) {
    tx = e.changedTouches[0].clientX; ty = e.changedTouches[0].clientY;
  }, { passive: true });
  document.addEventListener('touchend', function (e) {
    var dx = e.changedTouches[0].clientX - tx;
    var dy = e.changedTouches[0].clientY - ty;
    if (Math.abs(dx) > 60 && Math.abs(dx) > Math.abs(dy)) { dx < 0 ? next() : prev(); }
  }, { passive: true });

  /* ---------- roda tetikus ---------- */
  var lock = 0;
  window.addEventListener('wheel', function (e) {
    e.preventDefault();
    var t = Date.now();
    if (t - lock < 560) return;
    lock = t;
    if (e.deltaY > 12) next(); else if (e.deltaY < -12) prev();
  }, { passive: false });

  /* ---------- layar penuh ---------- */
  function fullscreen() {
    if (document.fullscreenElement) document.exitFullscreen();
    else document.documentElement.requestFullscreen().catch(function () {});
  }
  document.getElementById('btnPrev').addEventListener('click', prev);
  document.getElementById('btnNext').addEventListener('click', next);
  document.getElementById('btnFull').addEventListener('click', fullscreen);
  document.getElementById('btnGrid').addEventListener('click', function () { toggleOverview(); });
  btnNotes.addEventListener('click', function () { toggleNotes(); });
  btnFace.addEventListener('click', function () { toggleFace(); });

  /* ---------- mulai ---------- */
  var start = 0;
  var m = /#s(\d+)/.exec(location.hash);
  if (m) start = parseInt(m[1], 10) - 1;
  i = -1;
  go(start);

  /* ?notes=1 -> panel catatan langsung terbuka (untuk latihan/rekaman) */
  if (/[?&]notes\b/.test(location.search)) toggleNotes(true);

  /* ?face=1 -> area wajah langsung aktif */
  if (/[?&]face\b/.test(location.search)) toggleFace(true);
})();
