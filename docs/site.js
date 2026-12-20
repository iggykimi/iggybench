const metrics = {
  chat: ['Chat requests per second', 'Highest tested rate within the latency limits. Longer bars mean more requests served.', 1],
  speed: ['Output tokens per second', 'One request at a time, 512 input and 1,024 output tokens. Calculated from median time per output token.', 0],
  quality: ['Correct category and urgency', '240 synthetic emails, 32 concurrent requests. Select a row for the 95% confidence interval. This measures one classification task.', 1],
  full: ['Cost per million output tokens', 'Estimated at each model’s highest passing chat rate. Lower is cheaper. Change the purchase price or operating hours to compare scenarios.', 2],
  power: ['GPU module power in watts', 'Mean power at each model’s own chat capacity. Throughput differs, so lower power alone does not imply better efficiency.', 0],
};
const get = id => document.getElementById(id);
let metric = 'chat';
let selected = '';
async function main() {
  const response = await fetch('./data.json');
  if (!response.ok) throw Error(response.status);
  const rows = await response.json();
  function draw() {
    const [label, note, decimals] = metrics[metric];
    get('heading').textContent = label;
    get('context').textContent = note;
    get('scenario').hidden = metric !== 'full';
    const key = metric === 'full' ? get('price').value : metric;
    const max = Math.max(...rows.map(r => r[key]));
    const direction = ['full', 'power'].includes(metric) ? 1 : -1;
    const order = [...rows].sort((a, b) => direction * (a[key] - b[key]));
    const chart = get('chart');
    chart.replaceChildren();
    for (const row of order) {
      const button = document.createElement('button');
      const value = row[key];
      button.setAttribute('aria-pressed', String(row.name === selected));
      button.textContent = row.name + (row.grid === 'coarse' ? ' †' : '');
      const track = document.createElement('span');
      track.className = 'track';
      const bar = document.createElement('span');
      bar.style.width = (value || 0) / max * 100 + '%';
      track.append(bar);
      const number = document.createElement('strong');
      number.textContent = value == null ? '—' : (metric === 'full' ? '€' : '') + value.toFixed(decimals) + (metric === 'quality' ? '%' : '');
      button.append(track, number);
      if (row.name === selected) {
        const detail = document.createElement('small');
        detail.textContent = 'Chat passed at ' + row.chat + ' req/s and failed at ' + row.fail + ' req/s. ' +
          (row.interval ? 'Email accuracy, 95% CI: ' + row.interval.map(v => v.toFixed(1)).join('–') + '%' : 'Email accuracy not measured.');
        button.append(detail);
      }
      button.onclick = () => {
        selected = selected === row.name ? '' : row.name;
        const index = order.indexOf(row);
        draw();
        chart.children[index].focus({preventScroll:true});
      };
      chart.append(button);
    }
  }
  for (const button of get('metrics').children) button.onclick = () => {
    metric = button.dataset.key;
    for (const other of get('metrics').children) other.setAttribute('aria-pressed', String(other === button));
    draw();
  };
  get('price').onchange = draw;
  draw();
}
main().catch(() => { get('chart').textContent = 'Chart unavailable. The measurements are in the table below.'; });
