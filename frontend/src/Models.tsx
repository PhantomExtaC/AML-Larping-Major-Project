import models from './mock/models.json'

export default function Models() {
  return (
    <>
      <h1>Models</h1>
      <p>Saved validation results. Switching models and shadow comparison are not built yet.</p>
      <div className="scroll">
        <table>
          <thead><tr><th>Model</th><th>Status</th><th>PR-AUC</th><th>ROC-AUC</th><th>Best iteration</th><th>Rows</th></tr></thead>
          <tbody>
            {models.map((m) => (
              <tr key={m.model}>
                <td>{m.model}</td>
                <td>{m.model === 'xgboost_f4_v1' ? 'Active' : 'Not loadable yet'}</td>
                <td>{m.pr_auc.toFixed(3)}</td>
                <td>{m.roc_auc.toFixed(3)}</td>
                <td>{m.best_iteration}</td>
                <td>{m.rows.toLocaleString('en-GB')}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  )
}
