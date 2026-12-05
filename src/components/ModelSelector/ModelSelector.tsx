import type { ChangeEvent } from 'react';
import type { ModelInfo, ModelsResponse } from '../../services/types';
import './ModelSelector.css';

interface ModelSelectorProps {
  models: ModelsResponse | null;
  classifier: string;
  segmenter: string;
  onChange: (next: { classifier?: string; segmenter?: string }) => void;
  disabled?: boolean;
  error?: string | null;
}

function formatParams(params: number | null): string {
  if (!params) return '';
  if (params >= 1_000_000) return `${(params / 1_000_000).toFixed(1)}M params`;
  if (params >= 1_000) return `${(params / 1_000).toFixed(0)}K params`;
  return `${params} params`;
}

function describeSelection(list: ModelInfo[], key: string): ModelInfo | undefined {
  return list.find((item) => item.key === key);
}

export function ModelSelector({
  models,
  classifier,
  segmenter,
  onChange,
  disabled = false,
  error = null,
}: ModelSelectorProps) {
  const classifiers = models?.classifiers ?? [];
  const segmenters = models?.segmenters ?? [];

  const selectedClassifier = describeSelection(classifiers, classifier);
  const selectedSegmenter = describeSelection(segmenters, segmenter);

  const handleClassifier = (e: ChangeEvent<HTMLSelectElement>) => {
    onChange({ classifier: e.target.value });
  };

  const handleSegmenter = (e: ChangeEvent<HTMLSelectElement>) => {
    onChange({ segmenter: e.target.value });
  };

  return (
    <div className="model-selector card">
      <div className="model-selector-header">
        <h2 className="model-selector-title">Models</h2>
        <span className="model-selector-subtitle">Choose which network runs each stage</span>
      </div>

      {error && <p className="model-selector-error">⚠️ {error}</p>}

      <div className="model-row">
        <label className="model-field">
          <span className="model-field-label">Classifier</span>
          <select
            className="model-select"
            value={classifier}
            onChange={handleClassifier}
            disabled={disabled || classifiers.length === 0}
          >
            {classifiers.map((m) => (
              <option key={m.key} value={m.key}>
                {m.label}
                {models?.defaults.classifier === m.key ? ' (default)' : ''}
              </option>
            ))}
          </select>
        </label>

        {selectedClassifier && (
          <p className="model-field-hint">
            {selectedClassifier.description}
            {selectedClassifier.params ? ` · ${formatParams(selectedClassifier.params)}` : ''}
            {` · ${selectedClassifier.input_size}px input`}
            {' · '}
            <span className={selectedClassifier.loaded ? 'model-warm' : 'model-cold'}>
              {selectedClassifier.loaded ? 'resident' : 'loads on first run'}
            </span>
          </p>
        )}
      </div>

      <div className="model-row">
        <label className="model-field">
          <span className="model-field-label">Segmenter</span>
          <select
            className="model-select"
            value={segmenter}
            onChange={handleSegmenter}
            disabled={disabled || segmenters.length === 0}
          >
            {segmenters.map((m) => (
              <option key={m.key} value={m.key}>
                {m.label}
                {models?.defaults.segmenter === m.key ? ' (default)' : ''}
              </option>
            ))}
          </select>
        </label>

        {selectedSegmenter && (
          <p className="model-field-hint">
            {selectedSegmenter.description}
            {` · ${selectedSegmenter.input_size}px input`}
            {' · '}
            <span className={selectedSegmenter.loaded ? 'model-warm' : 'model-cold'}>
              {selectedSegmenter.loaded ? 'resident' : 'loads on first run'}
            </span>
          </p>
        )}
      </div>

      {segmenter && (
        <p className="model-selector-note">
          Segmentation runs only when the classifier predicts a tumor — healthy scans stop after
          classification.
        </p>
      )}
    </div>
  );
}
