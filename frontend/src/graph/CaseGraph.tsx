import cytoscape from 'cytoscape'
import fcose from 'cytoscape-fcose'
import { useEffect, useRef, useState } from 'react'
import { useDemo } from '../state/mode'

cytoscape.use(fcose)

// MADE-UP sample in the shape of the graph response (13.7). Money stays as strings.
const sample = {
  truncated: true,
  nodes: [
    { id: 'ACC-1', flagged: true, total_in: '41200.00', total_out: '40950.00', reasons: ['cycle'] },
    { id: 'ACC-2', flagged: true, total_in: '9800.00', total_out: '9700.00', reasons: ['cycle'] },
    { id: 'ACC-3', flagged: false, total_in: '9700.00', total_out: '9600.00', reasons: ['cycle'] },
    { id: 'ACC-4', flagged: false, total_in: '0.00', total_out: '31400.00', reasons: [] },
  ],
  edges: [
    { source: 'ACC-1', target: 'ACC-2', amount_sum: '9800.00' },
    { source: 'ACC-2', target: 'ACC-3', amount_sum: '9700.00' },
    { source: 'ACC-3', target: 'ACC-1', amount_sum: '9600.00' },
    { source: 'ACC-4', target: 'ACC-1', amount_sum: '31400.00' },
  ],
  patterns: [{ kind: 'cycle', nodes: ['ACC-1', 'ACC-2', 'ACC-3'] }],
}
const injected = ['ACC-1', 'ACC-2', 'ACC-3'] // pretend truth, Demo mode only

export default function CaseGraph() {
  const box = useRef<HTMLDivElement>(null)
  const view = useRef<cytoscape.Core | null>(null)
  const [run, setRun] = useState(0)
  const [demo] = useDemo()
  const [selected, setSelected] = useState(sample.nodes[0])

  useEffect(() => {
    const cycle = sample.patterns[0].nodes
    const cy = cytoscape({
      container: box.current,
      elements: [
        ...sample.nodes.slice(0, 150).map((n) => ({
          data: { id: n.id },
          classes: [n.flagged ? 'flagged' : '', demo && injected.includes(n.id) ? 'injected' : ''].join(' '),
        })),
        ...sample.edges.map((e) => ({
          data: { source: e.source, target: e.target, amount: e.amount_sum },
          classes: cycle.includes(e.source) && cycle.includes(e.target) ? 'pattern' : '',
        })),
      ],
      style: [
        { selector: 'node', style: { label: 'data(id)', width: 36, height: 36, 'background-color': '#3478D4', 'border-width': 2, 'border-color': '#fff', color: '#172033', 'font-size': 11, 'text-valign': 'bottom', 'text-margin-y': 6 } },
        { selector: 'node.flagged', style: { 'border-width': 4, 'border-color': '#D99A24' } },
        { selector: 'node.injected', style: { 'background-color': '#B85C5C' } },
        { selector: 'node:selected', style: { 'overlay-color': '#174EA6', 'overlay-opacity': 0.18, 'overlay-padding': 8 } },
        { selector: 'edge', style: { width: 1.5, label: 'data(amount)', 'font-size': 10, color: '#697586', 'text-background-color': '#fff', 'text-background-opacity': 1, 'curve-style': 'bezier', 'target-arrow-shape': 'triangle', 'line-color': '#A8B6CC', 'target-arrow-color': '#A8B6CC' } },
        { selector: 'edge.pattern', style: { 'line-color': '#174EA6', 'target-arrow-color': '#174EA6' } },
      ],
      layout: { name: 'fcose', idealEdgeLength: 140, nodeRepulsion: 9000, padding: 48 } as cytoscape.LayoutOptions,
    })
    view.current = cy
    cy.on('tap', 'node', (e) => setSelected(sample.nodes.find((n) => n.id === e.target.id())!))
    return () => cy.destroy()
  }, [demo, run])

  const zoom = (factor: number) => {
    const cy = view.current
    if (cy) cy.zoom({ level: cy.zoom() * factor, renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 } })
  }

  return (
    <>
      <h1>Case graph</h1>
      <p className="sub">Made-up sample of money moving between accounts. {demo ? 'Demo mode shows made-up truth.' : 'Analyst mode hides truth.'} Change the mode on Live demo.</p>
      <div className="filters">
        <button className="ghost" onClick={() => zoom(1.25)}>Zoom in</button>
        <button className="ghost" onClick={() => zoom(0.8)}>Zoom out</button>
        <button className="ghost" onClick={() => view.current?.fit(undefined, 48)}>Fit to screen</button>
        <button className="ghost" onClick={() => setRun(run + 1)}>Reset layout</button>
      </div>
      <div className="split" style={{ marginTop: 0 }}>
        <div>
          <div ref={box} className="graph" />
          <div className="legend">
            <span><i />Account</span>
            <span><i style={{ border: '3px solid var(--medium)' }} />Flagged</span>
            {demo && <span><i style={{ background: '#B85C5C' }} />Injected (demo)</span>}
            <span>Dark blue arrows: cycle</span>
          </div>
        </div>
        <aside className="card">
          <h2>{selected.id}</h2>
          <p>Money in<br /><b>{selected.total_in}</b></p>
          <p>Money out<br /><b>{selected.total_out}</b></p>
          <p>Reasons<br /><b>{selected.reasons.join(', ') || 'none'}</b></p>
          <p>Flagged<br /><b>{selected.flagged ? 'Yes' : 'No'}</b></p>
          {sample.truncated && <p className="note">This graph is truncated. Expanding neighbours needs the backend.</p>}
        </aside>
      </div>
    </>
  )
}
