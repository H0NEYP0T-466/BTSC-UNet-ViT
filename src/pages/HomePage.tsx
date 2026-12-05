import { useEffect, useState } from 'react';
import { Header } from '../components/Header/Header';
import { Footer } from '../components/Footer/Footer';
import { UploadCard } from '../components/UploadCard/UploadCard';
import { ModelSelector } from '../components/ModelSelector/ModelSelector';
import { ImagePreview } from '../components/ImagePreview/ImagePreview';
import { PreprocessedGallery } from '../components/PreprocessedGallery/PreprocessedGallery';
import { SegmentationOverlay } from '../components/SegmentationOverlay/SegmentationOverlay';
import { PredictionCard } from '../components/PredictionCard/PredictionCard';
import { apiClient } from '../services/api';
import type { InferenceResponse, ModelsResponse } from '../services/types';
import './HomePage.css';

// Server defaults, used until /api/models answers (and if it never does).
const FALLBACK_CLASSIFIER = 'effnetv2b2';
const FALLBACK_SEGMENTER = 'unetpp';

export function HomePage() {
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<InferenceResponse | null>(null);

  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [modelsError, setModelsError] = useState<string | null>(null);
  const [classifier, setClassifier] = useState(FALLBACK_CLASSIFIER);
  const [segmenter, setSegmenter] = useState(FALLBACK_SEGMENTER);

  // Ask the backend what is deployable, and adopt its defaults.
  useEffect(() => {
    let cancelled = false;

    apiClient
      .getModels()
      .then((catalogue) => {
        if (cancelled) return;
        setModels(catalogue);
        setModelsError(null);
        setClassifier((current) => current || catalogue.defaults.classifier);
        setSegmenter((current) => current || catalogue.defaults.segmenter);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        console.error('[HomePage] Failed to load model catalogue:', err);
        setModelsError('Could not load the model list — using server defaults.');
      });

    return () => {
      cancelled = true;
    };
  }, []);

  const handleModelChange = (next: { classifier?: string; segmenter?: string }) => {
    if (next.classifier) setClassifier(next.classifier);
    if (next.segmenter) setSegmenter(next.segmenter);
  };

  const handleUpload = async (file: File, skipPreprocessing: boolean) => {
    console.log('[HomePage] Starting inference:', {
      file: file.name,
      skipPreprocessing,
      classifier,
      segmenter,
    });
    setIsLoading(true);
    setError(null);
    setResult(null);

    try {
      const response = await apiClient.runInference(file, {
        skipPreprocessing,
        classifier,
        segmenter,
      });
      console.log('[HomePage] Inference completed:', response);

      if (!response.image_id || !response.preprocessing || !response.classification) {
        throw new Error('Incomplete response from API');
      }

      setResult(response);

      // The catalogue tracks which models are resident; refresh so the
      // "loads on first run" badges turn into "resident" after a request.
      apiClient.getModels().then(setModels).catch(() => undefined);
    } catch (err: unknown) {
      console.error('[HomePage] Inference failed:', err);
      const error = err as { response?: { data?: { detail?: string } }; message?: string };
      setError(error.response?.data?.detail || error.message || 'Failed to process image. Please try again.');
    } finally {
      setIsLoading(false);
    }
  };

  const usedModels = result?.models;

  return (
    <div className="home-page">
      <Header />

      <main className="main-content">
        <div className="container">
          <div className="content-grid">
            {/* Upload Section */}
            <div className="upload-section">
              <ModelSelector
                models={models}
                classifier={classifier}
                segmenter={segmenter}
                onChange={handleModelChange}
                disabled={isLoading}
                error={modelsError}
              />

              <UploadCard onUpload={handleUpload} isLoading={isLoading} />

              {error && (
                <div className="error-message">
                  <p className="error-text">⚠️ {error}</p>
                </div>
              )}
            </div>

            {/* Results Section */}
            {result && (
              <div className="results-section">
                {/* Original Image */}
                <div className="result-item">
                  <ImagePreview
                    imageUrl={apiClient.getResourceUrl(result.original_url)}
                    title="Original Image"
                  />
                </div>

                {/* Preprocessing Gallery - Only show if preprocessing was done */}
                {Object.keys(result.preprocessing).length > 0 && (
                  <div className="result-item">
                    <PreprocessedGallery
                      images={{
                        grayscale: result.preprocessing.grayscale ? apiClient.getResourceUrl(result.preprocessing.grayscale) : undefined,
                        denoised: result.preprocessing.denoised ? apiClient.getResourceUrl(result.preprocessing.denoised) : undefined,
                        motion_reduced: result.preprocessing.motion_reduced ? apiClient.getResourceUrl(result.preprocessing.motion_reduced) : undefined,
                        contrast: result.preprocessing.contrast ? apiClient.getResourceUrl(result.preprocessing.contrast) : undefined,
                        sharpened: result.preprocessing.sharpened ? apiClient.getResourceUrl(result.preprocessing.sharpened) : undefined,
                        normalized: apiClient.getResourceUrl(result.preprocessing.normalized!),
                      }}
                    />
                  </div>
                )}
                <div className="result-item">
                  <PredictionCard
                    className={result.classification.class}
                    confidence={result.classification.confidence}
                    probabilities={result.classification.probabilities}
                    logits={result.classification.logits}
                  />
                </div>

                {result.tumor_segmentation && (
                  <div className="result-item">
                    <SegmentationOverlay
                      title={`Tumor Segmentation${usedModels?.segmenter_name ? ` — ${usedModels.segmenter_name}` : ''}`}
                      maskUrl={apiClient.getResourceUrl(result.tumor_segmentation.mask)}
                      overlayUrl={apiClient.getResourceUrl(result.tumor_segmentation.overlay)}
                      segmentedUrl={apiClient.getResourceUrl(result.tumor_segmentation.segmented)}
                    />
                  </div>
                )}

                {/* Metadata */}
                <div className="result-item">
                  <div className="metadata-card card">
                    <h3 className="metadata-title">Processing Metadata</h3>
                    <div className="metadata-grid">
                      <div className="metadata-item">
                        <span className="metadata-label">Image ID:</span>
                        <span className="metadata-value">{result.image_id}</span>
                      </div>
                      <div className="metadata-item">
                        <span className="metadata-label">Duration:</span>
                        <span className="metadata-value">
                          {result.duration_seconds.toFixed(2)}s
                        </span>
                      </div>
                      <div className="metadata-item">
                        <span className="metadata-label">Class:</span>
                        <span className="metadata-value">{result.classification.class}</span>
                      </div>
                      <div className="metadata-item">
                        <span className="metadata-label">Confidence:</span>
                        <span className="metadata-value">
                          {(result.classification.confidence * 100).toFixed(2)}%
                        </span>
                      </div>
                      {usedModels && (
                        <div className="metadata-item">
                          <span className="metadata-label">Classifier:</span>
                          <span className="metadata-value">{usedModels.classifier_name}</span>
                        </div>
                      )}
                      {usedModels?.segmenter_name && (
                        <div className="metadata-item">
                          <span className="metadata-label">Segmenter:</span>
                          <span className="metadata-value">{usedModels.segmenter_name}</span>
                        </div>
                      )}
                      {usedModels && (
                        <div className="metadata-item">
                          <span className="metadata-label">Preprocessing:</span>
                          <span className="metadata-value">
                            {usedModels.preprocessing_applied ? 'applied' : 'off'}
                          </span>
                        </div>
                      )}
                      {result.segmentation_stats && (
                        <div className="metadata-item">
                          <span className="metadata-label">Mask area:</span>
                          <span className="metadata-value">
                            {result.segmentation_stats.mask_area_pct.toFixed(2)}%
                          </span>
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      </main>

      <Footer />
    </div>
  );
}
