/** Model registry. Additional trained models can be added here later. */

const registry = [
  {
    id: 'baseline_mlp',
    configUrl: 'models/model_config.json',
  },
];

export function listModels() {
  return registry.slice();
}

export async function loadModelConfig(id = 'baseline_mlp') {
  const entry = registry.find((item) => item.id === id);
  if (!entry) {
    throw new Error(`Unknown model: ${id}`);
  }
  const response = await fetch(entry.configUrl);
  if (!response.ok) {
    throw new Error('Could not load model metadata.');
  }
  return response.json();
}
