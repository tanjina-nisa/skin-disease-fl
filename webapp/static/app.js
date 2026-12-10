(function () {
  var $ = function (s) { return document.querySelector(s); };

  // scan page: preview, drag and drop, counter, busy overlay
  var input = $('#image'), form = $('#scan-form');
  if (input && form) {
    var pv = $('#pv'), drop = $('#drop'), dt = $('#drop-t'), url = null;
    function show(f) {
      if (!f) return;
      if (url) URL.revokeObjectURL(url);
      url = URL.createObjectURL(f);
      pv.textContent = '';
      var im = document.createElement('img'); im.src = url; im.alt = ''; pv.appendChild(im);
      dt.textContent = f.name;
    }
    input.addEventListener('change', function () { show(input.files[0]); });
    ['dragenter', 'dragover'].forEach(function (e) { drop.addEventListener(e, function (ev) { ev.preventDefault(); drop.classList.add('over'); }); });
    ['dragleave', 'drop'].forEach(function (e) { drop.addEventListener(e, function (ev) { ev.preventDefault(); drop.classList.remove('over'); }); });
    drop.addEventListener('drop', function (ev) {
      if (ev.dataTransfer.files.length) { input.files = ev.dataTransfer.files; show(input.files[0]); }
    });
    var ta = $('#symptoms'), cnt = $('#cnt');
    var upd = function () { cnt.textContent = ta.value.length; };
    ta.addEventListener('input', upd); upd();
    form.addEventListener('submit', function () {
      if (input.files.length && ta.value.trim()) {
        $('#busy-img').src = url; $('#busy').hidden = false;
      }
    });
  }

  // result page: bars + counter
  var bars = document.querySelectorAll('.fill');
  if (bars.length) {
    setTimeout(function () { bars.forEach(function (b) { b.style.width = b.getAttribute('data-w') + '%'; }); }, 80);
    var c = $('#count');
    if (c) {
      var v = parseInt(c.getAttribute('data-v'), 10), n = 0;
      var iv = setInterval(function () { n += Math.max(1, Math.round(v / 20)); if (n >= v) { n = v; clearInterval(iv); } c.textContent = n + '%'; }, 40);
    }
  }

  // delete confirmation
  document.querySelectorAll('form[data-confirm]').forEach(function (f) {
    f.addEventListener('submit', function (e) { if (!window.confirm(f.getAttribute('data-confirm'))) e.preventDefault(); });
  });
})();
