//! Python bindings: `ctxlearn._core.prequential(X, Y, S, params: dict) -> (yhat, status, info)`.

use ctxlearn::{Overflow, Params};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn params_from(d: &Bound<'_, PyDict>) -> PyResult<Params> {
    let mut p = Params::default();
    macro_rules! get {
        ($name:ident, $ty:ty) => {
            if let Some(v) = d.get_item(stringify!($name))? {
                p.$name = v.extract::<$ty>()?;
            }
        };
    }
    get!(radius, f64);
    get!(neighbourhood, f64);
    get!(tau, f64);
    get!(n_min, usize);
    get!(destroy, f64);
    get!(ema, f64);
    get!(capacity, usize);
    get!(memory, usize);
    get!(length_scale, f64);
    get!(noise, f64);
    get!(refresh, usize);
    get!(adapt_every, usize);
    get!(adapt_steps, usize);
    get!(adapt_rate, f64);
    get!(sensitivity_range, f64);
    get!(zone_follows, bool);
    get!(errors_on_failure, bool);
    get!(neighbours_predict, bool);
    get!(boundary_split, f64);
    get!(dormancy, bool);
    get!(conflict, f64);
    get!(conflict_rate, f64);
    get!(wake, f64);
    if let Some(v) = d.get_item("overflow")? {
        p.overflow = match v.extract::<String>()?.as_str() {
            "forget" => Overflow::Forget,
            "split" => Overflow::Split,
            o => return Err(PyValueError::new_err(format!("unknown overflow {o:?}"))),
        };
    }
    Ok(p)
}

#[pyfunction]
fn prequential<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    s: PyReadonlyArray1<'py, f64>,
    params: &Bound<'py, PyDict>,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<u8>>,
    Bound<'py, PyDict>,
)> {
    let p = params_from(params)?;
    let xa = x.as_array();
    let d = xa.ncols();
    let xs: Vec<f64> = xa.iter().copied().collect(); // row-major copy
    let ys = y.as_slice()?.to_vec();
    let ss = s.as_slice()?.to_vec();
    let (yhat, status, info) = py.allow_threads(|| ctxlearn::prequential(&xs, &ys, &ss, d, &p));
    let out = PyDict::new(py);
    out.set_item("agents", info.agents)?;
    out.set_item("created", info.created)?;
    out.set_item("destroyed", info.destroyed)?;
    out.set_item("splits", info.splits)?;
    Ok((yhat.into_pyarray(py), status.into_pyarray(py), out))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn fit_predict<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    s: PyReadonlyArray1<'py, f64>,
    xt: PyReadonlyArray2<'py, f64>,
    st: PyReadonlyArray1<'py, f64>,
    params: &Bound<'py, PyDict>,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<u8>>,
    Bound<'py, PyDict>,
)> {
    let p = params_from(params)?;
    let d = x.as_array().ncols();
    let xs: Vec<f64> = x.as_array().iter().copied().collect();
    let xts: Vec<f64> = xt.as_array().iter().copied().collect();
    let (ys, ss, sts) = (
        y.as_slice()?.to_vec(),
        s.as_slice()?.to_vec(),
        st.as_slice()?.to_vec(),
    );
    let (yhat, status, info) =
        py.allow_threads(|| ctxlearn::fit_predict(&xs, &ys, &ss, &xts, &sts, d, &p));
    let out = PyDict::new(py);
    out.set_item("agents", info.agents)?;
    out.set_item("created", info.created)?;
    out.set_item("destroyed", info.destroyed)?;
    out.set_item("splits", info.splits)?;
    Ok((yhat.into_pyarray(py), status.into_pyarray(py), out))
}

/// A live collective, for learning in chunks and looking at the organisation between them.
#[pyclass(unsendable, name = "Collective")]
struct PyCollective {
    c: ctxlearn::Collective,
}

#[pymethods]
impl PyCollective {
    #[new]
    fn new(d: usize, params: &Bound<'_, PyDict>) -> PyResult<Self> {
        Ok(PyCollective {
            c: ctxlearn::Collective::new(d, params_from(params)?),
        })
    }

    /// Prequential pass over a chunk: predict, then learn, each row. Returns (yhat, status).
    fn learn<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
        s: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<u8>>)> {
        let xa = x.as_array();
        let (ys, ss) = (y.as_slice()?, s.as_slice()?);
        let mut yh = Vec::with_capacity(ys.len());
        let mut st = Vec::with_capacity(ys.len());
        for (t, row) in xa.rows().into_iter().enumerate() {
            let r: Vec<f64> = row.iter().copied().collect();
            let (v, k) = self.c.predict_one(&r, ss[t]);
            yh.push(v);
            st.push(k);
            self.c.learn_one(&r, ys[t], ss[t]);
        }
        Ok((yh.into_pyarray(py), st.into_pyarray(py)))
    }

    /// Predict without learning. Returns (yhat, status, answering agent id; 0 = the source).
    fn predict<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
        s: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<(
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<u8>>,
        Bound<'py, PyArray1<u64>>,
    )> {
        let xa = x.as_array();
        let ss = s.as_slice()?;
        let (mut yh, mut st, mut id) = (Vec::new(), Vec::new(), Vec::new());
        for (t, row) in xa.rows().into_iter().enumerate() {
            let r: Vec<f64> = row.iter().copied().collect();
            let (v, k) = self.c.predict_one(&r, ss[t]);
            yh.push(v);
            st.push(k);
            id.push(self.c.answering(&r));
        }
        Ok((
            yh.into_pyarray(py),
            st.into_pyarray(py),
            id.into_pyarray(py),
        ))
    }

    /// The agents answering at one point x: (ids, weights summing to 1, values, gradients (k, d)). Empty when the
    /// source answers. The prediction is sum(weights * values); its gradient is sum(weights * gradients).
    fn explain<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<(
        Bound<'py, PyArray1<u64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray2<f64>>,
    )> {
        let r = x.as_slice()?.to_vec();
        let out = self.c.explain(&r);
        let k = out.len();
        let d = self.c.d;
        let g: Vec<f64> = out.iter().flat_map(|o| o.3.iter().copied()).collect();
        let g2 = numpy::ndarray::Array2::from_shape_vec((k, d), g)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((
            out.iter().map(|o| o.0).collect::<Vec<_>>().into_pyarray(py),
            out.iter().map(|o| o.1).collect::<Vec<_>>().into_pyarray(py),
            out.iter().map(|o| o.2).collect::<Vec<_>>().into_pyarray(py),
            g2.into_pyarray(py),
        ))
    }

    /// The examples in the memory of agent `id`, oldest first: (inputs (n, d), outputs (n,)).
    fn memory<'py>(
        &self,
        py: Python<'py>,
        id: u64,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>)> {
        let a = self
            .c
            .agent(id)
            .ok_or_else(|| PyValueError::new_err(format!("no living agent {id}")))?;
        let (xs, ys) = a.memory();
        let x2 = numpy::ndarray::Array2::from_shape_vec((ys.len(), self.c.d), xs)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((x2.into_pyarray(py), ys.into_pyarray(py)))
    }

    /// The organisation now: one row per living agent (id, lo, hi, ls, err, errsrc, n, useful, retractions,
    /// extensions).
    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = self.c.d;
        let agents: Vec<&ctxlearn::agent::Agent> = self.c.slots.iter().flatten().collect();
        let k = agents.len();
        let mat = |f: &dyn Fn(&ctxlearn::agent::Agent) -> &Vec<f64>| -> Vec<f64> {
            agents.iter().flat_map(|a| f(a).iter().copied()).collect()
        };
        let to2 = |v: Vec<f64>| -> PyResult<Bound<'py, PyArray2<f64>>> {
            Ok(numpy::ndarray::Array2::from_shape_vec((k, d), v)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py))
        };
        let out = PyDict::new(py);
        out.set_item(
            "id",
            agents
                .iter()
                .map(|a| a.id)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        out.set_item("lo", to2(mat(&|a| &a.lo))?)?;
        out.set_item("hi", to2(mat(&|a| &a.hi))?)?;
        out.set_item("ls", to2(mat(&|a| &a.ls))?)?;
        out.set_item(
            "err",
            agents
                .iter()
                .map(|a| a.err)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        out.set_item(
            "errsrc",
            agents
                .iter()
                .map(|a| a.errsrc)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        out.set_item(
            "n",
            agents
                .iter()
                .map(|a| a.n() as u64)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        out.set_item(
            "useful",
            agents
                .iter()
                .map(|a| self.c.is_useful(a))
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        out.set_item(
            "retractions",
            agents
                .iter()
                .map(|a| a.retractions as u64)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        out.set_item(
            "extensions",
            agents
                .iter()
                .map(|a| a.extensions as u64)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        out.set_item(
            "born",
            agents
                .iter()
                .map(|a| a.born as u64)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        out.set_item(
            "parent",
            agents
                .iter()
                .map(|a| a.parent)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        out.set_item(
            "seen",
            agents
                .iter()
                .map(|a| a.seen)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        out.set_item("t", self.c.t)?;
        out.set_item(
            "dormant",
            agents
                .iter()
                .map(|a| a.dormant)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        out.set_item(
            "conflict",
            agents
                .iter()
                .map(|a| a.fail)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        out.set_item(
            "err_ref",
            agents
                .iter()
                .map(|a| a.err_ref)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        out.set_item(
            "dormancies",
            agents
                .iter()
                .map(|a| a.dormancies as u64)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        out.set_item(
            "wakes",
            agents
                .iter()
                .map(|a| a.wakes as u64)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        out.set_item(
            "last_active",
            agents
                .iter()
                .map(|a| a.last_active as u64)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        out.set_item("boundary_splits", self.c.boundary_splits)?;
        let i = self.c.info();
        out.set_item("created", i.created)?;
        out.set_item("destroyed", i.destroyed)?;
        out.set_item("splits", i.splits)?;
        Ok(out)
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(prequential, m)?)?;
    m.add_function(wrap_pyfunction!(fit_predict, m)?)?;
    m.add_class::<PyCollective>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
