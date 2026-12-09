const pyodideUrl = 'https://cdn.jsdelivr.net/pyodide/v0.27.7/full/';
const packagePath = '/project/cellfree_mimo_research';
const files = ['__init__.py', 'cellfree_core.py', 'demo_simulation.py', 'gnn_numpy.py', 'gnn_weights.npz'];
let initialization;

async function initialize() {
  if (!self.loadPyodide) importScripts(`${pyodideUrl}pyodide.js`);
  const python = await self.loadPyodide({ indexURL: pyodideUrl });
  python.FS.mkdirTree(packagePath);
  const assets = files.map(async filename => {
    const response = await fetch(new URL(filename, self.location.href));
    if (!response.ok) throw new Error(`无法加载仿真资源 ${filename}（${response.status}）`);
    python.FS.writeFile(`${packagePath}/${filename}`, new Uint8Array(await response.arrayBuffer()));
  });
  await Promise.all([python.loadPackage('numpy'), ...assets]);
  python.runPython(`
import json
import sys
from functools import partial

sys.path.insert(0, '/project')
from cellfree_mimo_research.demo_simulation import simulate
from cellfree_mimo_research.gnn_numpy import load_weights, predict_powers

predictor = partial(predict_powers, load_weights('${packagePath}/gnn_weights.npz'))

def run_simulation(query):
    try:
        return json.dumps({'data': simulate(query, predictor)})
    except ValueError as exc:
        return json.dumps({'error': str(exc)})
`);
  return python;
}

self.onmessage = async ({ data: query }) => {
  if (!initialization) {
    initialization = initialize().catch(error => {
      initialization = undefined;
      throw error;
    });
  }
  try {
    const python = await initialization;
    python.globals.set('scenario_query', query);
    self.postMessage(JSON.parse(python.runPython('run_simulation(scenario_query)')));
  } catch (error) {
    console.error(error);
    self.postMessage({ error: '浏览器仿真运行失败。请确认网络可访问仿真资源后重试。' });
  }
};
