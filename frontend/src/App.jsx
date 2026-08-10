import React, { useState } from 'react';
import Papa from 'papaparse';
import { 
  ResponsiveContainer, 
  ComposedChart, 
  Line, 
  XAxis, 
  YAxis, 
  CartesianGrid, 
  Tooltip, 
  Legend 
} from 'recharts';

function App() {
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  
  const [historicalData, setHistoricalData] = useState(null);
  const [forecastData, setForecastData] = useState(null);
  const [generatedTime, setGeneratedTime] = useState(null);

  const handleFileChange = (e) => {
    const selected = e.target.files[0];
    if (selected) {
      setFile(selected);
      setError(null);
      setForecastData(null);
      
      Papa.parse(selected, {
        header: true,
        dynamicTyping: true,
        skipEmptyLines: true,
        complete: (results) => {
          try {
            const data = results.data;
            const timeCol = Object.keys(data[0]).find(c => 
              ['timestamp', 'time', 'date', 'datetime', 'date_time'].includes(c.toLowerCase())
            );
            const demandCol = Object.keys(data[0]).find(c => 
              ['nat_demand', 'demand', 'load'].includes(c.toLowerCase())
            );

            if (!timeCol || !demandCol) return;

            data.sort((a, b) => new Date(a[timeCol]) - new Date(b[timeCol]));
            const last48 = data.slice(-48).map(row => ({
              timestamp: row[timeCol],
              historical: row[demandCol]
            }));
            
            setHistoricalData(last48);
          } catch (err) {
            console.error("Error processing CSV for chart:", err);
          }
        }
      });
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
        throw new Error(data.detail || "An unexpected error occurred.");
      }

      setForecastData(data.forecast);
      
      const now = new Date();
      const month = now.toLocaleString('en-US', { month: 'short' });
      const day = now.getDate();
      const time = now.toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit', hour12: false });
      setGeneratedTime(`${month} ${day}, ${time}`);
    } catch (err) {
      setError(err.message === "Failed to fetch" 
        ? "Failed to fetch. Make sure your FastAPI backend is running on port 8000." 
        : err.message
      );
    } finally {
      setLoading(false);
    }
  };

  const getChartData = () => {
    if (!historicalData && !forecastData) return [];
    
    let chartData = [];
    if (historicalData) {
      chartData = historicalData.map(d => ({ ...d })); 
    }
    
    if (forecastData) {
      const forecastFormatted = forecastData.map(f => ({
        timestamp: f.timestamp,
        forecast: f.predicted_demand_mw
      }));
      
      if (chartData.length > 0) {
        const lastIndex = chartData.length - 1;
        chartData[lastIndex].forecast = chartData[lastIndex].historical;
      }
      
      chartData = [...chartData, ...forecastFormatted];
    }
    
    return chartData.map(d => {
      const date = new Date(d.timestamp);
      const mm = String(date.getMonth() + 1).padStart(2, '0');
      const dd = String(date.getDate()).padStart(2, '0');
      const hh = String(date.getHours()).padStart(2, '0');
      const min = String(date.getMinutes()).padStart(2, '0');
      return {
        ...d,
        displayTime: `${mm}-${dd} ${hh}:${min}`
      };
    });
  };

  const chartData = getChartData();

  return (
    <div style={{ fontFamily: 'Arial, sans-serif', padding: '20px', maxWidth: '900px' }}>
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
          <table border="1" cellPadding="10" style={{ borderCollapse: 'collapse', marginBottom: '40px' }}>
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

          <div style={{ border: '1px solid #ccc', padding: '20px' }}>
            <h3 style={{ textAlign: 'center', marginTop: 0 }}>Live Grid Forecast (Generated: {generatedTime})</h3>
            <div style={{ width: '100%', height: '400px' }}>
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={chartData} margin={{ top: 20, right: 30, left: 20, bottom: 40 }}>
                  <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.5} />
                  
                  <XAxis 
                    dataKey="displayTime" 
                    tick={{ fontSize: 11 }}
                    tickMargin={10}
                    angle={-45}
                    textAnchor="end"
                    label={{ value: 'Time', position: 'insideBottom', offset: -30 }}
                  />
                  
                  <YAxis 
                    domain={['auto', 'auto']}
                    tick={{ fontSize: 11 }}
                    label={{ value: 'Demand (MW)', angle: -90, position: 'insideLeft', offset: -5 }}
                  />
                  
                  <Tooltip />
                  <Legend verticalAlign="top" height={36} />
                  
                  <Line 
                    type="monotone" 
                    dataKey="historical" 
                    name="Historical Demand (Past 48 Hrs)" 
                    stroke="#1f77b4" 
                    strokeWidth={2} 
                    dot={false}
                    activeDot={{ r: 5 }}
                    isAnimationActive={false}
                  />
                  
                  <Line 
                    type="monotone" 
                    dataKey="forecast" 
                    name="Forecast (Next 6 Hrs)" 
                    stroke="#ff7f0e" 
                    strokeWidth={2} 
                    dot={{ r: 4, fill: '#ff7f0e' }}
                    activeDot={{ r: 5 }}
                    isAnimationActive={false}
                  />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
