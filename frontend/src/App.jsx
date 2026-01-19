import { useEffect, useState } from "react";
import axios from "axios";

const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";

export default function App() {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const onFileChange = (event) => {
    const selected = event.target.files?.[0];
    if (!selected) return;
    setFile(selected);
    setResult(null);
    setError("");
    const url = URL.createObjectURL(selected);
    setPreviewUrl(url);
  };

  const submit = async () => {
    if (!file) {
      setError("Please choose an MRI image before submitting.");
      return;
    }
    setLoading(true);
    setError("");
    try {
      const formData = new FormData();
      formData.append("file", file);
      const response = await axios.post(`${API_BASE}/predict`, formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });
      setResult(response.data);
    } catch (err) {
      const message =
        err.response?.data?.detail ||
        err.message ||
        "Request failed. Please retry.";
      setError(message);
    } finally {
      setLoading(false);
    }
  };

  const reset = () => {
    setFile(null);
    setPreviewUrl("");
    setResult(null);
    setError("");
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-6xl flex-col gap-3 px-6 py-6 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <p className="text-sm font-semibold text-indigo-600">Healthcare AI</p>
            <h1 className="text-2xl font-bold text-slate-900">
              Brain Stroke Detection (MRI)
            </h1>
            <p className="text-sm text-slate-600">
              Upload an MRI slice, get a prediction, and view a Grad-CAM heatmap.
            </p>
          </div>
          <div className="text-right text-xs text-slate-500">
            Stack: React + Tailwind · FastAPI · PyTorch · Grad-CAM
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-6 py-10">
        <div className="grid gap-6 lg:grid-cols-3">
          <section className="lg:col-span-2">
            <div className="rounded-2xl bg-white p-6 shadow-sm ring-1 ring-slate-100">
              <div className="flex items-center justify-between">
                <div>
                  <h2 className="text-lg font-semibold text-slate-900">Upload MRI</h2>
                  <p className="text-sm text-slate-600">
                    Accepted types: JPEG, PNG. Data stays on this demo server.
                  </p>
                </div>
                {file && (
                  <button
                    className="text-sm font-semibold text-indigo-600 hover:text-indigo-700"
                    onClick={reset}
                  >
                    Reset
                  </button>
                )}
              </div>

              <div className="mt-6 flex flex-col gap-4">
                <label
                  htmlFor="file"
                  className="flex cursor-pointer items-center justify-center rounded-xl border-2 border-dashed border-slate-300 bg-slate-50 px-4 py-10 text-center text-sm text-slate-600 transition hover:border-indigo-300 hover:bg-indigo-50"
                >
                  <div>
                    <p className="font-semibold">
                      {file ? "Change MRI image" : "Click to upload MRI image"}
                    </p>
                    <p className="mt-1 text-xs text-slate-500">
                      Drag & drop also works
                    </p>
                  </div>
                  <input
                    id="file"
                    type="file"
                    accept="image/png,image/jpeg"
                    className="hidden"
                    onChange={onFileChange}
                  />
                </label>

                {previewUrl && (
                  <div className="flex items-center gap-4 rounded-xl border border-slate-200 bg-slate-50 p-4">
                    <img
                      src={previewUrl}
                      alt="Preview"
                      className="h-24 w-24 rounded-lg object-cover ring-1 ring-slate-200"
                    />
                    <div className="text-sm text-slate-700">
                      <p className="font-medium">{file?.name}</p>
                      <p className="text-xs text-slate-500">
                        Size: {(file.size / 1024).toFixed(1)} KB
                      </p>
                      <p className="text-xs text-slate-500">
                        Will be resized to 224x224 for the model.
                      </p>
                    </div>
                  </div>
                )}

                <div className="flex flex-wrap items-center gap-3">
                  <button
                    onClick={submit}
                    disabled={loading}
                    className="inline-flex items-center justify-center rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:bg-indigo-300"
                  >
                    {loading ? "Analyzing..." : "Run Prediction"}
                  </button>
                  <p className="text-xs text-slate-500">
                    The backend responds with prediction, confidence, and Grad-CAM.
                  </p>
                </div>

                {error && (
                  <div className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-sm text-rose-700">
                    {error}
                  </div>
                )}
              </div>
            </div>
          </section>

          <section>
            <div className="rounded-2xl bg-white p-6 shadow-sm ring-1 ring-slate-100">
              <h3 className="text-lg font-semibold text-slate-900">Result</h3>
              <p className="text-sm text-slate-600">
                Includes model label, confidence, and explainability heatmap.
              </p>

              {!result && (
                <div className="mt-6 rounded-lg border border-dashed border-slate-200 bg-slate-50 px-4 py-8 text-sm text-slate-500">
                  No prediction yet. Upload an image and click "Run Prediction".
                </div>
              )}

              {result && (
                <div className="mt-4 space-y-4">
                  <div className="flex items-center justify-between rounded-lg border border-slate-100 bg-indigo-50 px-4 py-3">
                    <div>
                      <p className="text-xs uppercase tracking-wide text-indigo-600">
                        Prediction
                      </p>
                      <p className="text-lg font-semibold text-slate-900">
                        {result.predicted_label === "stroke"
                          ? "Stroke Detected"
                          : "No Stroke Detected"}
                      </p>
                    </div>
                    <div className="text-right">
                      <p className="text-xs text-slate-600">Confidence</p>
                      <p className="text-lg font-semibold text-slate-900">
                        {(result.confidence * 100).toFixed(1)}%
                      </p>
                    </div>
                  </div>

                  {result.heatmap_base64 && (
                    <div className="space-y-2">
                      <p className="text-xs font-semibold text-slate-600">Grad-CAM</p>
                      <img
                        src={`data:image/png;base64,${result.heatmap_base64}`}
                        alt="Grad-CAM heatmap"
                        className="w-full rounded-lg border border-slate-200 shadow-sm"
                      />
                    </div>
                  )}

                  {result.message && (
                    <p className="text-xs text-slate-500">{result.message}</p>
                  )}
                </div>
              )}
            </div>
          </section>
        </div>

        <section className="mt-10 grid gap-6 md:grid-cols-3">
          <div className="rounded-2xl bg-white p-5 shadow-sm ring-1 ring-slate-100">
            <p className="text-xs font-semibold uppercase tracking-wide text-indigo-600">
              Pipeline
            </p>
            <p className="mt-2 text-sm text-slate-600">
              Upload → FastAPI → PyTorch heuristic CNN → Softmax → Grad-CAM overlay.
            </p>
          </div>
          <div className="rounded-2xl bg-white p-5 shadow-sm ring-1 ring-slate-100">
            <p className="text-xs font-semibold uppercase tracking-wide text-indigo-600">
              Notes
            </p>
            <p className="mt-2 text-sm text-slate-600">
              Current model is a deterministic heuristic. Swap weights with a trained
              ResNet/EfficientNet later without changing the API.
            </p>
          </div>
          <div className="rounded-2xl bg-white p-5 shadow-sm ring-1 ring-slate-100">
            <p className="text-xs font-semibold uppercase tracking-wide text-indigo-600">
              Security
            </p>
            <p className="mt-2 text-sm text-slate-600">
              Keep MRI data private. Use HTTPS in production. Add auth if storing PHI.
            </p>
          </div>
        </section>
      </main>
    </div>
  );
}
