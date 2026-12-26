document.querySelectorAll('.picks button').forEach((b) => b.addEventListener('click', () => {
  document.querySelectorAll('.picks button').forEach((o) => o.setAttribute('aria-pressed', o === b));
  document.querySelectorAll('.page li').forEach((li) => li.classList.toggle('hit', li.dataset.k === b.dataset.k));
}));
const bars = document.getElementById('bars'), th = document.getElementById('th'), rows = [...bars.children];
rows.forEach((li) => { li.style.setProperty('--w', li.dataset.s * 100 + '%'); const b = document.createElement('b'); b.textContent = (+li.dataset.s).toFixed(2); li.append(b); });
function cut() {
  const t = +th.value; bars.style.setProperty('--t', t * 100 + '%');
  document.getElementById('thOut').textContent = t.toFixed(2);
  rows.forEach((li) => li.classList.toggle('gone', +li.dataset.s < t));
  document.getElementById('kept').textContent = rows.filter((li) => +li.dataset.s >= t).length + ' of 8 specs kept';
}
th.addEventListener('input', cut); cut();
