use js_sys::{Function, Object, Promise, Reflect};
use voice_turns::{Platform, software_renderer};
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::JsFuture;
use web_sys::{OffscreenCanvas, WebGl2RenderingContext, WebglDebugRendererInfo, WebglLoseContext};

/// The worker's browser, probing WebGPU and WebGL2 through JavaScript.
pub struct Browser;

impl Platform for Browser {
    async fn hardware_gpu(&self) -> bool {
        hardware_webgpu().await
    }

    fn hardware_webgl(&self) -> bool {
        hardware_webgl()
    }

    fn now(&self) -> f64 {
        crate::scope()
            .performance()
            .map_or_else(js_sys::Date::now, |performance| performance.now())
    }
}

fn property(target: &JsValue, name: &str) -> JsValue {
    Reflect::get(target, &name.into()).unwrap_or(JsValue::UNDEFINED)
}

/// Whether the browser offers a WebGPU adapter that is neither a fallback nor a software renderer.
async fn hardware_webgpu() -> bool {
    let gpu = property(&crate::scope().navigator(), "gpu");
    let Ok(request) = property(&gpu, "requestAdapter").dyn_into::<Function>() else {
        return false;
    };
    let options = Object::new();
    if Reflect::set(
        &options,
        &"powerPreference".into(),
        &"high-performance".into(),
    )
    .is_err()
    {
        return false;
    }
    let Ok(promise) = request
        .call1(&gpu, &options)
        .and_then(|value| value.dyn_into::<Promise>())
    else {
        return false;
    };
    let Ok(adapter) = JsFuture::from(promise).await else {
        return false;
    };
    if adapter.is_null() || adapter.is_undefined() {
        return false;
    }
    let info = property(&adapter, "info");
    if property(&info, "isFallbackAdapter").is_truthy()
        || property(&adapter, "isFallbackAdapter").is_truthy()
    {
        return false;
    }
    let name = ["vendor", "architecture", "device", "description"]
        .iter()
        .filter_map(|key| property(&info, key).as_string())
        .collect::<Vec<_>>()
        .join(" ");
    !software_renderer(&name)
}

/// Whether WebGL2 runs on a hardware renderer without a major performance caveat.
fn hardware_webgl() -> bool {
    let Ok(canvas) = OffscreenCanvas::new(1, 1) else {
        return false;
    };
    let options = Object::new();
    if Reflect::set(
        &options,
        &"failIfMajorPerformanceCaveat".into(),
        &true.into(),
    )
    .is_err()
    {
        return false;
    }
    let Ok(Some(context)) = canvas.get_context_with_context_options("webgl2", &options) else {
        return false;
    };
    let Ok(gl) = context.dyn_into::<WebGl2RenderingContext>() else {
        return false;
    };
    let parameter = match gl.get_extension("WEBGL_debug_renderer_info") {
        Ok(Some(_)) => WebglDebugRendererInfo::UNMASKED_RENDERER_WEBGL,
        _ => WebGl2RenderingContext::RENDERER,
    };
    let renderer = gl
        .get_parameter(parameter)
        .ok()
        .and_then(|value| value.as_string());
    if let Ok(Some(extension)) = gl.get_extension("WEBGL_lose_context") {
        extension
            .unchecked_into::<WebglLoseContext>()
            .lose_context();
    }
    renderer.is_some_and(|name| !software_renderer(&name))
}
