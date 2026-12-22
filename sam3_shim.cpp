// Minimal C interface to sam3.h, used by sam3_server.py through ctypes.
#include "sam3.h"
#include <algorithm>

struct shim { std::shared_ptr<sam3_model> model; sam3_state_ptr state; sam3_result result; };

extern "C" {
void * shim_load(const char * path, int n_threads, int use_gpu) {
    sam3_params p;
    p.model_path = path;
    p.n_threads  = n_threads;
    p.use_gpu    = use_gpu != 0;
    auto s = std::make_unique<shim>();
    s->model = sam3_load_model(p);
    if (!s->model) return nullptr;
    s->state = sam3_create_state(*s->model, p);
    return s->state ? s.release() : nullptr;
}

const char * shim_backend(void * h) { return sam3_backend_name(*static_cast<shim *>(h)->model); }

// rgb: w*h*3 bytes. Returns the number of detections, or -1 on failure.
int shim_segment(void * h, const char * rgb, int w, int h_px, const char * prompt, float threshold) {
    auto & s = *static_cast<shim *>(h);
    sam3_image img;
    img.width = w; img.height = h_px;
    img.data.assign(rgb, rgb + size_t(w) * h_px * 3);
    if (!sam3_encode_image(*s.state, *s.model, img)) return -1;
    sam3_pcs_params p;
    p.text_prompt     = prompt;
    p.score_threshold = threshold;
    p.nms_threshold   = 0.5f;  // the 0.1 default drops touching objects, e.g. meshed gears
    s.result = sam3_segment_pcs(*s.state, *s.model, p);
    for (auto & d : s.result.detections)
        if (d.mask.data.size() != size_t(w) * h_px) return -1;
    return int(s.result.detections.size());
}

// Copies the last result out: scores[n], boxes[n*4], masks[n*h*w].
void shim_fetch(void * h, float * scores, float * boxes, unsigned char * masks) {
    for (auto & d : static_cast<shim *>(h)->result.detections) {
        *scores++ = d.score;
        *boxes++ = d.box.x0; *boxes++ = d.box.y0; *boxes++ = d.box.x1; *boxes++ = d.box.y1;
        masks = std::copy(d.mask.data.begin(), d.mask.data.end(), masks);
    }
}
}
