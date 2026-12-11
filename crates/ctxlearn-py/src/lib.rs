//! Python bindings: `ctxlearn._core.prequential(X, Y, S, params: dict) -> (yhat, status, info)`.

use ctxlearn::{Overflow, Params};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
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

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(prequential, m)?)?;
    m.add_function(wrap_pyfunction!(fit_predict, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
