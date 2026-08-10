import React, { useState } from 'react';

function App() {
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [forecastData, setForecastData] = useState(null);

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      setFile(e.target.files[0]);
      setError(null);
    }
  };

  const handleGenerateForecast = async () => {
    if (!file) {
      setError("Please upload a CSV file first.");
      return;
    }

    setLoading(true);
    setError(null);
    setForecastData(null);

    const formData = new FormData();
    formData.append('file', file);

    try {
      const response = await fetch('http://127.0.0.1:8000/predict', {
        method: 'POST',
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "An unexpected error occurred during prediction.");
      }

      setForecastData(data.forecast);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <h1>ElectroDemand AI - Basic Test UI</h1>
      
      <div style={{ marginBottom: '20px', padding: '10px', border: '1px solid #ccc' }}>
        <h3>1. Upload CSV Data</h3>
        <input type="file" accept=".csv" onChange={handleFileChange} />
        <br /><br />
        <button onClick={handleGenerateForecast} disabled={loading || !file}>
          {loading ? "Processing..." : "Generate Forecast"}
        </button>
      </div>

      {error && (
        <div style={{ color: 'red', marginBottom: '20px' }}>
          <strong>Error: </strong> {error}
        </div>
      )}

      {forecastData && (
        <div>
          <h3>2. Forecast Results</h3>
          <table border="1" cellPadding="10" style={{ borderCollapse: 'collapse' }}>
            <thead>
              <tr>
                <th>Timestamp</th>
                <th>Predicted Demand (MW)</th>
              </tr>
            </thead>
            <tbody>
              {forecastData.map((item, idx) => (
                <tr key={idx}>
                  <td>{item.timestamp}</td>
                  <td>{item.predicted_demand_mw.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

export default App;
