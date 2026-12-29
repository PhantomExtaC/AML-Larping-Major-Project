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
  const [demo] = useDemo()
  const [selected, setSelected] = useState(sample.nodes[0])

  useEffect(() => {
    const cycle = sample.patterns[0].nodes
    const cy = cytoscape({
      container: box.current,
      elements: [
        ...sample.nodes.slice(0, 150).map((n) => ({
          data: { id: n.id, size: 20 + Math.log10(1 + Number(n.total_in) + Number(n.total_out)) * 8 },
          classes: [n.flagged ? 'flagged' : '', demo && injected.includes(n.id) ? 'injected' : ''].join(' '),
        })),
        ...sample.edges.map((e) => ({
          data: { source: e.source, target: e.target, width: Math.log10(Number(e.amount_sum)) },
          classes: cycle.includes(e.source) && cycle.includes(e.target) ? 'pattern' : '',
        })),
      ],
      style: [
        { selector: 'node', style: { label: 'data(id)', width: 'data(size)', height: 'data(size)', 'background-color': '#6b7a93', 'font-size': 11 } },
        { selector: 'node.flagged', style: { 'border-width': 4, 'border-color': '#d68a00' } },
        { selector: 'node.injected', style: { 'background-color': '#c23b3b' } },
        { selector: 'edge', style: { width: 'data(width)', 'curve-style': 'bezier', 'target-arrow-shape': 'triangle', 'line-color': '#b5bfd0', 'target-arrow-color': '#b5bfd0' } },
        { selector: 'edge.pattern', style: { 'line-color': '#1456b8', 'target-arrow-color': '#1456b8' } },
      ],
      layout: { name: 'fcose' },
    })
    cy.on('tap', 'node', (e) => setSelected(sample.nodes.find((n) => n.id === e.target.id())!))
    return () => cy.destroy()
  }, [demo])

  return (
    <>
      <h1>Case graph (made-up sample)</h1>
      {sample.truncated && <p className="note">This graph is truncated. Expanding neighbours needs the backend.</p>}
      <p>{demo ? 'Demo mode: red circles are injected (made-up truth).' : 'Analyst mode: truth is hidden.'} Change the mode on Live demo.</p>
      <p>Blue arrows: cycle. Amber outline: flagged account.</p>
      <div ref={box} className="graph" />
      <p><b>{selected.id}</b>: in {selected.total_in}, out {selected.total_out}. Reasons: {selected.reasons.join(', ') || 'none'}.</p>
    </>
  )
}
