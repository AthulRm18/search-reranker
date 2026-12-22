import { useCallback, useEffect, useRef, useState } from "react"
import { ArrowDown, ArrowUp, LoaderCircle, Shuffle } from "lucide-react"
import "./App.css"

const API_BASE =
  import.meta.env.VITE_API_URL || (import.meta.env.DEV ? "http://localhost:8000" : "https://atl5-rerank.hf.space")

const LABELS = { E: "Exact", S: "Substitute", C: "Complement", I: "Irrelevant" }
const TOP = 10
// Row sizes in px. These match --row, --cut and --gutter in App.css on wide screens.
const ROW = 54
const CUT = 36
const GUTTER = 128

const number = (x) => x.toLocaleString("en-US")
const percent = (x) => `${Math.round(x * 100)}%`
const signed = (x) => `${x < 0 ? "−" : "+"}${Math.abs(x).toFixed(3)}`
const rowTop = (rank) => (rank - 1) * ROW + (rank > TOP ? CUT : 0)

async function getJson(path, signal) {
  const response = await fetch(`${API_BASE}${path}`, { signal })
  if (!response.ok) throw new Error(`API returned ${response.status}`)
  return response.json()
}

function Mark() {
  return (
    <svg width="24" height="24" viewBox="0 0 32 32" fill="none" stroke="currentColor" strokeWidth="3.5" strokeLinecap="round" aria-hidden="true">
      <path d="M4 23C16 23 16 9 28 9M4 9c12 0 12 14 24 14" />
    </svg>
  )
}

function Move({ change }) {
  if (change === 0) return <span className="move" />
  const Icon = change > 0 ? ArrowUp : ArrowDown
  const text = `${change > 0 ? "Up" : "Down"} ${Math.abs(change)}`
  return (
    <span className={change > 0 ? "move move-up" : "move"} role="img" aria-label={text}>
      <Icon size={13} strokeWidth={2.5} aria-hidden="true" />
      {Math.abs(change)}
    </span>
  )
}

function Row({ product, after, active, onActive }) {
  const { rank, rank_change: change, brand, title, label, product_id: id } = product
  const showBrand = brand && !title.toLowerCase().includes(brand.toLowerCase())
  const travel = after ? rowTop(rank + change) - rowTop(rank) : 0
  return (
    <li
      className={`row${rank === TOP + 1 ? " row-after-cut" : ""}${active === id ? " row-active" : ""}`}
      style={after ? { "--travel": `${travel}px` } : undefined}
      onMouseEnter={() => onActive(id)}
      onMouseLeave={() => onActive(null)}
    >
      <span className="rank">{rank}</span>
      {after && <Move change={change} />}
      <span className="title" title={title}>
        <span>
          {showBrand && <b>{brand} </b>}
          {title}
        </span>
      </span>
      {label && (
        <span className="label">
          <span className={`swatch swatch-${label}`} aria-hidden="true" />
          {LABELS[label]}
        </span>
      )}
    </li>
  )
}

function Lines({ products, active }) {
  const height = rowTop(products.length) + ROW
  const middle = (rank) => rowTop(rank) + ROW / 2
  // Grey lines first, so exact and irrelevant products stay visible on top.
  const weight = { E: 2, I: 1 }
  const ordered = [...products].sort((a, b) => (weight[a.label] ?? 0) - (weight[b.label] ?? 0))
  return (
    <svg className="lines" viewBox={`0 0 ${GUTTER} ${height}`} height={height} aria-hidden="true">
      {ordered.map((p) => {
        const from = middle(p.rank + p.rank_change)
        const to = middle(p.rank)
        return (
          <path
            key={p.product_id}
            className={`line-${p.label}${active === p.product_id ? " line-active" : ""}`}
            d={`M6 ${from}C${GUTTER / 2} ${from} ${GUTTER / 2} ${to} ${GUTTER - 6} ${to}`}
          />
        )
      })}
    </svg>
  )
}

function Board({ result }) {
  const [active, setActive] = useState(null)
  const [side, setSide] = useState("after")
  const count = result.after.length
  return (
    <>
      <div className="switch" role="group" aria-label="Choose which order to show">
        <button type="button" aria-pressed={side === "before"} onClick={() => setSide("before")}>Keyword order</button>
        <button type="button" aria-pressed={side === "after"} onClick={() => setSide("after")}>Re-ranked order</button>
      </div>
      <div className={`board${active ? " board-focused" : ""}${result.judged ? "" : " board-plain"}`}>
        <section className={`side-before${side === "before" ? "" : " side-hidden"}`}>
          <h3>Keyword order <span>BM25</span></h3>
          <ol className="rows">
            {result.before.map((p) => <Row key={p.product_id} product={p} active={active} onActive={setActive} />)}
          </ol>
        </section>
        <Lines products={result.after} active={active} />
        <section className={`side-after${side === "after" ? "" : " side-hidden"}`}>
          <h3>Re-ranked order <span>trained model</span></h3>
          <ol className="rows">
            {result.after.map((p) => <Row key={p.product_id} product={p} after active={active} onActive={setActive} />)}
          </ol>
        </section>
        {count > TOP && (
          <div className="cut" style={{ bottom: `calc(${count - TOP} * var(--row))` }}>
            <span>{result.judged ? `The quality score counts only the ${TOP} above` : `Top ${TOP} above`}</span>
          </div>
        )}
      </div>
    </>
  )
}

function Summary({ result }) {
  const count = result.after.length
  const time = `${count} products re-ranked in ${Math.round(result.latency_ms)} ms.`
  if (!result.judged) {
    return <p className="result-summary">{time} People have not labelled this search, so it has no quality score.</p>
  }
  const change = result.ndcg_after - result.ndcg_before
  const verb = Math.abs(change) < 0.0005 ? "stayed at" : change > 0 ? "rose from" : "fell from"
  return (
    <p className="result-summary">
      Ranking quality {verb} {verb !== "stayed at" && `${result.ndcg_before.toFixed(3)} to `}
      <strong>{result.ndcg_after.toFixed(3)}</strong>, where 1 is a perfect top 10. {time}
    </p>
  )
}

function Result({ result, stale }) {
  if (result.after.length === 0) {
    return (
      <p className="notice">
        No products match “{result.query}”. The demo catalogue is small and mostly electronics. Try “usb c charger”.
      </p>
    )
  }
  return (
    <section className={stale ? "result result-stale" : "result"}>
      <h2>{result.query}</h2>
      <Summary result={result} />
      {result.judged && (
        <ul className="legend" aria-label="What people said about each product">
          <li><span className="swatch swatch-E" /> Exact match</li>
          <li><span className="swatch" /> Substitute or complement</li>
          <li><span className="swatch swatch-I" /> Irrelevant</li>
        </ul>
      )}
      <Board key={result.key} result={result} />
    </section>
  )
}

function Gain({ value, low, span }) {
  const at = (x) => `${((x - low) / span) * 100}%`
  return (
    <div className="gain" aria-hidden="true">
      <span className="gain-zero" style={{ left: at(0) }} />
      {value !== 0 && (
        <span
          className={value < 0 ? "gain-bar gain-bar-loss" : "gain-bar"}
          style={{ left: at(Math.min(0, value)), width: `${(Math.abs(value) / span) * 100}%` }}
        />
      )}
    </div>
  )
}

function Benchmark({ report }) {
  const rows = Object.entries(report.results)
  const gains = rows.map(([, row]) => row.vs_bm25[0])
  const low = Math.min(...gains)
  const span = Math.max(...gains) - low
  return (
    <section className="benchmark" aria-labelledby="benchmark">
      <h2 id="benchmark">Every method, same {number(report.test_queries)} queries</h2>
      <p>
        Scores are NDCG@10 on the official Amazon ESCI test set for the US: {number(report.test_pairs)} results labelled by
        people, none used for training.
      </p>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th scope="col">Method</th>
              <th scope="col" className="number">Score</th>
              <th scope="col" className="number">Against BM25</th>
              <th scope="col" className="number">95% range</th>
              <th scope="col"><span aria-hidden="true">Worse or better than BM25</span></th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([name, row]) => {
              const [mean, from, to] = row.vs_bm25
              return (
                <tr key={name} className={name === report.final_model ? "final" : undefined}>
                  <th scope="row">{name}</th>
                  <td className="number">{row["ndcg@10"].toFixed(3)}</td>
                  <td className="number">{mean === 0 ? "baseline" : signed(mean)}</td>
                  <td className="number">{mean === 0 ? "" : `${signed(from)} to ${signed(to)}`}</td>
                  <td className="gain-cell"><Gain value={mean} low={low} span={span} /></td>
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
  const [slow, setSlow] = useState(false)
  const [error, setError] = useState(null)
  const pending = useRef(null)
  const runs = useRef(0)

  const compare = useCallback(async (params) => {
    pending.current?.abort()
    const controller = new AbortController()
    pending.current = controller
    setLoading(true)
    setError(null)
    try {
      const data = await getJson(`/compare?${new URLSearchParams(params)}`, controller.signal)
      runs.current += 1
      setResult({ ...data, key: runs.current })
    } catch (e) {
      if (e.name === "AbortError") return
      setResult(null)
      setError("The ranking server did not answer. Wait a moment, then try again.")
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
        // Keep the visitor's own search if they typed one while this was loading.
        if (!pending.current) choose(list.start)
      })
      .catch((e) => {
        if (e.name === "AbortError") return
        setError("The ranking server did not answer. It may be starting up, so reload in a minute.")
        setLoading(false)
      })
    return () => controller.abort()
  }, [choose])

  useEffect(() => {
    if (!loading) return
    const timer = setTimeout(() => setSlow(true), 5000)
    return () => {
      clearTimeout(timer)
      setSlow(false)
    }
  }, [loading])

  const submit = (event) => {
    event.preventDefault()
    if (!text.trim()) return
    setSelected("")
    compare({ q: text.trim() })
  }

  const random = () => choose(queries[Math.floor(Math.random() * queries.length)].query_id)

  return (
    <>
      <header className="band">
        <div className="wrap">
          <div className="band-top">
            <Mark /> ReRank
            <a href="https://github.com/AthulRm18/search-reranker">Source code</a>
          </div>
          <h1>Watch search results change places</h1>
          <p className="band-intro">
            Keyword search finds products that share your words. This model re-orders them by how well they match what you
            asked for.
          </p>
          {report && (
            <p className="band-proof">
              Across {number(report.test_queries)} test queries it beat keyword search on{" "}
              {percent(report.final_vs_bm25.better)} and did worse on {percent(report.final_vs_bm25.worse)}.
            </p>
          )}
          <div className="controls">
            <div className="control">
              <label htmlFor="query">Pick a search that people have labelled</label>
              <select id="query" className="field" value={selected} onChange={(e) => choose(e.target.value)} disabled={!queries.length}>
                <option value="" disabled>Choose a search</option>
                {queries.map((q) => <option key={q.query_id} value={q.query_id}>{q.query}</option>)}
              </select>
              <button type="button" className="button" onClick={random} disabled={!queries.length}>
                <Shuffle size={16} aria-hidden="true" /> Random
              </button>
            </div>
            <form className="control" onSubmit={submit}>
              <label htmlFor="own">Or type your own</label>
              <input id="own" className="field" value={text} maxLength={300} onChange={(e) => setText(e.target.value)} placeholder="wireless headphones" />
              <button type="submit" className="button button-main">Search</button>
            </form>
          </div>
        </div>
      </header>

      <main className="wrap">
        <div role="status">
          {loading && (!result || slow) && (
            <p className="notice">
              <LoaderCircle size={18} className="spin" aria-hidden="true" />
              {slow ? "Still working. The free server sleeps when idle and can take a minute to wake." : "Ranking products"}
            </p>
          )}
        </div>
        {error && <p className="notice notice-error" role="alert">{error}</p>}
        {result && <Result result={result} stale={loading} />}
        {report && <Benchmark report={report} />}
        <footer className="foot">
          <p>
            Products and labels come from Amazon’s public Shopping Queries Dataset. This is an independent project, not
            connected to Amazon.
          </p>
        </footer>
      </main>
    </>
  )
}
