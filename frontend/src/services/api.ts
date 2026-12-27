import axios from 'axios';

export type ModelId = 'custom_cnn' | 'mobilenet' | 'compare';
export type Prediction = { predicted_class: 'Cat' | 'Dog'; confidence: number; cat_probability: number; dog_probability: number; model: 'custom_cnn' | 'mobilenet'; inference_time_ms: number };
export type CompareResponse = { custom_cnn: Prediction; mobilenet: Prediction; models_agree: boolean };

const api = axios.create({ baseURL: import.meta.env.VITE_API_URL || 'http://localhost:8000' });
export async function predict(file: File, model: Exclude<ModelId, 'compare'>): Promise<Prediction> { const data = new FormData(); data.append('file', file); data.append('model', model); return (await api.post<Prediction>('/predict', data)).data; }
export async function compare(file: File): Promise<CompareResponse> { const data = new FormData(); data.append('file', file); return (await api.post<CompareResponse>('/compare', data)).data; }
