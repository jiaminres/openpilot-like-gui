// Region-only D3D11 staging texture. Construct, use and release on the sampler thread.
#define PY_SSIZE_T_CLEAN
#define NOMINMAX
#include <Python.h>
#include <d3d11.h>
#include <dxgi1_2.h>
#include <wrl/client.h>
#include <chrono>
#include <memory>
#include <new>

using Microsoft::WRL::ComPtr;
namespace {
constexpr char name[] = "guipilot.dxgi.session";

struct Failure { HRESULT hr; const char* op; };
void check(HRESULT hr, const char* op) {
    if (FAILED(hr)) throw Failure{hr, op};
}

// Avoid stalling Python input delivery while the driver initializes, waits or reads back.
struct WithoutGIL {
    PyThreadState* state = PyEval_SaveThread();
    ~WithoutGIL() { PyEval_RestoreThread(state); }
};

struct Session {
    DWORD owner = GetCurrentThreadId();
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    ComPtr<IDXGIOutputDuplication> duplication;
    ComPtr<ID3D11Texture2D> staging;
    ComPtr<IDXGIOutput> output;
    RECT desktop{};
    D3D11_BOX box{};
    LARGE_INTEGER frequency{};
    UINT width{}, height{};
    bool busy = false;

    void init(RECT area) {
        QueryPerformanceFrequency(&frequency);
        if (area.left >= area.right || area.top >= area.bottom)
            throw Failure{E_INVALIDARG, "empty region"};
        ComPtr<IDXGIFactory1> factory;
        check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "CreateDXGIFactory1");
        for (UINT i = 0; ; ++i) {
            ComPtr<IDXGIAdapter1> adapter;
            HRESULT hr = factory->EnumAdapters1(i, &adapter);
            if (hr == DXGI_ERROR_NOT_FOUND) break;
            check(hr, "EnumAdapters1");
            for (UINT j = 0; ; ++j) {
                ComPtr<IDXGIOutput> candidate;
                hr = adapter->EnumOutputs(j, &candidate);
                if (hr == DXGI_ERROR_NOT_FOUND) break;
                check(hr, "EnumOutputs");
                DXGI_OUTPUT_DESC desc{};
                check(candidate->GetDesc(&desc), "GetDesc");
                RECT rect = desc.DesktopCoordinates;
                if (!desc.AttachedToDesktop || area.left < rect.left || area.top < rect.top ||
                    area.right > rect.right || area.bottom > rect.bottom ||
                    desc.Rotation != DXGI_MODE_ROTATION_IDENTITY) continue;
                desktop = rect;
                output = candidate;
                width = area.right - area.left;
                height = area.bottom - area.top;
                box = {UINT(area.left - rect.left), UINT(area.top - rect.top), 0,
                       UINT(area.right - rect.left), UINT(area.bottom - rect.top), 1};
                check(D3D11CreateDevice(adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr,
                    D3D11_CREATE_DEVICE_BGRA_SUPPORT, nullptr, 0, D3D11_SDK_VERSION,
                    &device, nullptr, &context), "D3D11CreateDevice");
                ComPtr<IDXGIOutput1> out;
                check(output.As(&out), "IDXGIOutput1");
                check(out->DuplicateOutput(device.Get(), &duplication), "DuplicateOutput");
                D3D11_TEXTURE2D_DESC dest{};
                dest.Width = width;
                dest.Height = height;
                dest.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
                dest.MipLevels = dest.ArraySize = dest.SampleDesc.Count = 1;
                dest.Usage = D3D11_USAGE_STAGING;
                dest.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
                check(device->CreateTexture2D(&dest, nullptr, &staging), "staging texture");
                return;
            }
        }
        throw Failure{DXGI_ERROR_UNSUPPORTED, "region not on one unrotated display"};
    }

    // Return false only on a confirmed no-update interval or a pointer-only notification.
    bool acquire(UINT timeout, double& present) {
        DXGI_OUTPUT_DESC desc{};
        check(output->GetDesc(&desc), "GetDesc");
        if (!desc.AttachedToDesktop || desc.Rotation != DXGI_MODE_ROTATION_IDENTITY ||
            !EqualRect(&desc.DesktopCoordinates, &desktop))
            throw Failure{DXGI_ERROR_ACCESS_LOST, "display configuration changed"};
        DXGI_OUTDUPL_FRAME_INFO info{};
        ComPtr<IDXGIResource> resource;
        HRESULT hr = duplication->AcquireNextFrame(timeout, &info, &resource);
        if (hr == DXGI_ERROR_WAIT_TIMEOUT) return false;
        check(hr, "AcquireNextFrame");
        struct Lease {
            IDXGIOutputDuplication* api;
            ~Lease() { if (api) api->ReleaseFrame(); }
        } lease{duplication.Get()};
        // A pointer-only notification can be the very first successful
        // acquisition, with an uninitialized (often black) texture.
        bool changed = info.LastPresentTime.QuadPart > 0;
        if (changed) {
            ComPtr<ID3D11Texture2D> texture;
            check(resource.As(&texture), "desktop texture");
            D3D11_TEXTURE2D_DESC src{};
            texture->GetDesc(&src);
            if (src.Format != DXGI_FORMAT_B8G8R8A8_UNORM || src.Width < box.right ||
                src.Height < box.bottom || src.SampleDesc.Count != 1)
                throw Failure{DXGI_ERROR_UNSUPPORTED, "unexpected desktop texture"};
            context->CopySubresourceRegion(staging.Get(), 0, 0, 0, 0, texture.Get(), 0, &box);
            present = double(info.LastPresentTime.QuadPart) / double(frequency.QuadPart);
        }
        lease.api = nullptr;
        check(duplication->ReleaseFrame(), "ReleaseFrame");
        return changed;
    }

    void readback(unsigned char* out) {
        D3D11_MAPPED_SUBRESOURCE map{};
        check(context->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &map), "Map");
        for (UINT y = 0; y < height; ++y) {
            auto* row = static_cast<const unsigned char*>(map.pData) + size_t(y) * map.RowPitch;
            for (UINT x = 0; x < width; ++x, row += 4, out += 3) {
                out[0] = row[2]; out[1] = row[1]; out[2] = row[0];
            }
        }
        context->Unmap(staging.Get(), 0);
    }
};

PyObject* report(Failure error) {
    return PyErr_Format(PyExc_OSError, "DXGI: %s (0x%08x)", error.op, unsigned(error.hr));
}

void destroy(PyObject* capsule) {
    delete static_cast<Session*>(PyCapsule_GetPointer(capsule, name));
}

PyObject* open_source(PyObject*, PyObject* args) {
    RECT rect{};
    if (!PyArg_ParseTuple(args, "llll", &rect.left, &rect.top, &rect.right, &rect.bottom))
        return nullptr;
    try {
        auto session = std::make_unique<Session>();
        { WithoutGIL free; session->init(rect); }
        PyObject* result = PyCapsule_New(session.get(), name, destroy);
        if (result) session.release();
        return result;
    } catch (Failure failure) { return report(failure); }
      catch (std::bad_alloc&) { return PyErr_NoMemory(); }
}

PyObject* read(PyObject*, PyObject* args) {
    PyObject* capsule;
    int timeout;
    if (!PyArg_ParseTuple(args, "Oi", &capsule, &timeout)) return nullptr;
    auto* session = static_cast<Session*>(PyCapsule_GetPointer(capsule, name));
    if (!session) return nullptr;
    if (session->owner != GetCurrentThreadId() || session->busy || timeout < 0 || timeout > 100)
        return PyErr_Format(PyExc_ValueError, "invalid capture thread or wait");
    struct Busy {
        Session* value;
        ~Busy() { value->busy = false; }
    } guard{session};
    session->busy = true;
    PyObject* pixels = nullptr;
    try {
        double present = 0;
        bool ready;
        {
            WithoutGIL free;
            using namespace std::chrono;
            const auto deadline = steady_clock::now() + milliseconds(timeout);
            UINT remaining = UINT(timeout);
            for (;;) {
                ready = session->acquire(remaining, present);
                const auto left = deadline - steady_clock::now();
                if (ready || left <= steady_clock::duration::zero()) break;
                remaining = UINT(ceil<milliseconds>(left).count());
            }
        }
        if (!ready) Py_RETURN_NONE;
        Py_ssize_t n = Py_ssize_t(session->width) * session->height * 3;
        pixels = PyBytes_FromStringAndSize(nullptr, n);
        if (!pixels) return nullptr;
        auto* buffer = reinterpret_cast<unsigned char*>(PyBytes_AS_STRING(pixels));
        { WithoutGIL free; session->readback(buffer); }
        return Py_BuildValue("Nd", pixels, present);
    } catch (Failure failure) {
        Py_XDECREF(pixels);
        return report(failure);
    }
}

PyMethodDef methods[] = {
    {"open", open_source, METH_VARARGS, "Open one physical desktop rectangle."},
    {"read", read, METH_VARARGS, "Return (immutable RGB bytes, QPC seconds), or None if unchanged."},
    {nullptr, nullptr, 0, nullptr}
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_desktop_dxgi", nullptr, -1, methods};
}
PyMODINIT_FUNC PyInit__desktop_dxgi() { return PyModule_Create(&module); }
