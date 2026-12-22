import { useCallback, useEffect, useRef, useState } from "react"
import { ArrowDown, ArrowUp, Loader2, Search, Shuffle } from "lucide-react"
import "./App.css"

const API_BASE =
  import.meta.env.VITE_API_URL || (import.meta.env.DEV ? "http://localhost:8000" : "https://atl5-rerank.hf.space")

const LABELS = { E: "Exact", S: "Substitute", C: "Complement", I: "Irrelevant" }

const number = (x) => x.toLocaleString("en-US")

async function getJson(path, signal) {
  const response = await fetch(`${API_BASE}${path}`, { signal })
  if (!response.ok) throw new Error(`API returned ${response.status}`)
  return response.json()
}

function Logo({ size = 20 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="m3 16 4 4 4-4M7 20V4" stroke="var(--accent)" />
      <path d="m21 8-4-4-4 4M17 4v16" stroke="var(--text-muted)" />
    </svg>
  )
}

function RankChange({ value }) {
  if (value === 0) return null
  const up = value > 0
  const Icon = up ? ArrowUp : ArrowDown
  return (
    <span className={`rr-rank-change rr-rank-change--${up ? "up" : "down"}`} aria-label={`${up ? "Up" : "Down"} ${Math.abs(value)}`}>
      <Icon size={10} strokeWidth={3} aria-hidden="true" />
      {Math.abs(value)}
    </span>
  )
}

function ProductCard({ product, showChange }) {
  return (
    <li className="rr-product">
      <div className="rr-rank-col">
        <span className="rr-rank-num">{product.rank}</span>
        {showChange && <RankChange value={product.rank_change} />}
      </div>
      <div className="rr-product-detail">
        <div className="rr-product-meta">
          <span className="rr-product-brand">{product.brand || "No brand listed"}</span>
          {product.label && (
            <span className={`rr-label rr-label--${product.label}`}>{LABELS[product.label]}</span>
          )}
        </div>
        <p className="rr-product-title">{product.title}</p>
      </div>
    </li>
  )
}

function Column({ title, note, products, showChange }) {
  return (
    <section className="rr-column">
      <header className="rr-col-header">
        <h2 className="rr-col-title">{title}</h2>
        <span className="rr-col-note">{note}</span>
      </header>
      <ol className="rr-col-body">
        {products.map((p) => (
          <ProductCard key={p.product_id} product={p} showChange={showChange} />
        ))}
      </ol>
    </section>
  )
}

function Metric({ label, value, sub }) {
  return (
    <div className="rr-metric-tile">
      <div className="rr-metric-label">{label}</div>
      <div className="rr-metric-value">{value}</div>
      <div className="rr-metric-sub">{sub}</div>
    </div>
  )
}

function Metrics({ result }) {
  const change = result.ndcg_after - result.ndcg_before
  return (
    <div className="rr-metrics-strip">
      {result.judged ? (
        <>
          <Metric label="BM25 NDCG@10" value={result.ndcg_before.toFixed(3)} sub="Keyword baseline" />
          <Metric label="Re-ranked NDCG@10" value={result.ndcg_after.toFixed(3)} sub="Scored against human labels" />
          <Metric label="Change" value={`${change >= 0 ? "+" : "−"}${Math.abs(change).toFixed(3)}`} sub="For this query only" />
        </>
      ) : (
        <Metric label="Quality score" value="None" sub="Your own searches have no human labels" />
      )}
      <Metric label="Re-ranking time" value={`${Math.round(result.latency_ms)} ms`} sub={`${result.after.length} products, on CPU`} />
    </div>
  )
}

function Headline({ report }) {
  const score = (name) => report.results[name]["ndcg@10"].toFixed(3)
  const percent = (x) => `${Math.round(x * 100)}%`
  const { better, worse } = report.final_vs_bm25
  return (
    <p className="rr-headline">
      On {number(report.test_queries)} test queries, ranking quality rose from {score("BM25 (title)")} to{" "}
      <strong>{score(report.final_model)}</strong> (NDCG@10). The model did better than keyword search on {percent(better)}{" "}
      of queries and worse on {percent(worse)}.
    </p>
  )
}

function Benchmark({ report }) {
  return (
    <section className="rr-benchmark" aria-labelledby="benchmark-title">
      <h2 id="benchmark-title">Results on the full test set</h2>
      <p>
        {report.benchmark}: {number(report.test_queries)} queries and {number(report.test_pairs)} human-labelled results, none used
        for training. NDCG@10 measures how close the top 10 is to the best possible order, where 1 is perfect.
      </p>
      <div className="rr-table-wrap">
        <table>
          <thead>
            <tr>
              <th scope="col">Method</th>
              <th scope="col">NDCG@10</th>
              <th scope="col">Gain over BM25 (95% CI)</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(report.results).map(([name, row]) => {
              const [mean, low, high] = row.vs_bm25
              const signed = (x) => `${x < 0 ? "−" : "+"}${Math.abs(x).toFixed(3)}`
              return (
                <tr key={name} className={name === report.final_model ? "rr-final" : undefined}>
                  <th scope="row">{name}</th>
                  <td>{row["ndcg@10"].toFixed(3)}</td>
                  <td>{mean === 0 ? "Baseline" : `${signed(mean)} (${signed(low)} to ${signed(high)})`}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </section>
  )
}

export default function App() {
  const [queries, setQueries] = useState([])
  const [report, setReport] = useState(null)
  const [selected, setSelected] = useState("")
  const [text, setText] = useState("")
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const pending = useRef(null)

  const compare = useCallback(async (params) => {
    pending.current?.abort()
    const controller = new AbortController()
    pending.current = controller
    setLoading(true)
    setError(null)
    try {
      setResult(await getJson(`/compare?${new URLSearchParams(params)}`, controller.signal))
    } catch (e) {
      if (e.name === "AbortError") return
      setResult(null)
      setError("Could not reach the ranking API. Please try again in a moment.")
    }
    if (pending.current === controller) setLoading(false)
  }, [])

  const choose = useCallback(
    (id) => {
      setSelected(String(id))
      setText("")
      compare({ query_id: id })
    },
    [compare],
  )

  useEffect(() => {
    const controller = new AbortController()
    Promise.all([getJson("/queries", controller.signal), getJson("/evaluation", controller.signal)])
      .then(([list, evaluation]) => {
        setQueries(list.queries)
        setReport(evaluation)
        choose(list.start)
      })
      .catch((e) => {
        if (e.name === "AbortError") return
        setError("Could not reach the ranking API. It may be waking up, so try reloading in a minute.")
        setLoading(false)
      })
    return () => controller.abort()
  }, [choose])

  const submit = (event) => {
    event.preventDefault()
    if (!text.trim()) return
    setSelected("")
    compare({ q: text.trim() })
  }

  const surprise = () => choose(queries[Math.floor(Math.random() * queries.length)].query_id)

  return (
    <>
      <header className="rr-header">
        <div className="rr-header-inner">
          <Logo />
          <span className="rr-brand">ReRank</span>
          <a className="rr-header-link" href="https://github.com/AthulRm18/search-reranker">Source code</a>
        </div>
      </header>

      <main className="rr-main">
        <h1>Product search, re-ranked</h1>
        <p className="rr-intro">
          Keyword search finds products that share words with your query. This model re-orders them by how well they match
          what you asked for. Pick a test query to see both orders next to labels written by people.
        </p>
        {report && <Headline report={report} />}

        <div className="rr-controls">
          <label className="rr-field">
            <span>Test query with human labels</span>
            <select className="rr-input" value={selected} onChange={(e) => choose(e.target.value)} disabled={!queries.length}>
              <option value="" disabled>Choose a query</option>
              {queries.map((q) => (
                <option key={q.query_id} value={q.query_id}>{q.query}</option>
              ))}
            </select>
          </label>
          <button type="button" className="rr-btn rr-btn--secondary" onClick={surprise} disabled={!queries.length}>
            <Shuffle size={14} aria-hidden="true" /> Random
          </button>
          <form className="rr-search" onSubmit={submit}>
            <label className="rr-field">
              <span>Or try your own search</span>
              <input className="rr-input" value={text} maxLength={300} onChange={(e) => setText(e.target.value)} placeholder="wireless headphones" />
            </label>
            <button type="submit" className="rr-btn rr-btn--primary" disabled={!text.trim()}>
              <Search size={14} aria-hidden="true" /> Search
            </button>
          </form>
        </div>

        {error && <div className="rr-error" role="alert">{error}</div>}
        <div className="rr-status" role="status">
          {loading && (
            <>
              <Loader2 size={14} className="rr-spin" aria-hidden="true" /> Ranking products…
            </>
          )}
        </div>

        {result && (
          <div className={loading ? "rr-results rr-results--stale" : "rr-results"}>
            {result.after.length === 0 ? (
              <p className="rr-empty">
                No products match “{result.query}”. The demo has a small catalogue, mostly electronics, so try something like
                “usb c charger”.
              </p>
            ) : (
              <>
                <Metrics result={result} />
                <div className="rr-results-grid">
                  <Column title="Before: BM25" note="Keyword match" products={result.before} />
                  <Column title="After: re-ranked" note="Trained model" products={result.after} showChange />
                </div>
              </>
            )}
          </div>
        )}

        {report && <Benchmark report={report} />}
      </main>
    </>
  )
}
