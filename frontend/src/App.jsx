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

  const handleFileChange = (e) => {
    const selected = e.target.files[0];
    if (selected) {
      setFile(selected);
      setError(null);
      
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
      setError("Please select a CSV file.");
      return;
    }

    setLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append('file', file);

    try {
      const API_URL = import.meta.env.VITE_API_URL || 'https://electro-demand.onrender.com';
      const response = await fetch(`${API_URL}/predict`, {
        method: 'POST',
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "An unexpected error occurred.");
      }

      setForecastData(data.forecast);
    } catch (err) {
      setError(err.message === "Failed to fetch" 
        ? "Network error: The backend is unreachable (it may be sleeping or restarting)." 
        : err.message
      );
    } finally {
      setLoading(false);
    }
  };

  const handleStartOver = () => {
    setFile(null);
    setHistoricalData(null);
    setForecastData(null);
    setError(null);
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

  // Styles
  const bgDark = '#121212';
  const bgPanel = '#1e1e1e';
  const textWhite = '#ffffff';
  const electricBlue = '#007bff';
  
  return (
    <div style={{ 
      minHeight: '100vh', 
      backgroundColor: bgDark, 
      color: textWhite, 
      fontFamily: 'Arial, sans-serif',
      padding: '40px 20px',
      display: 'flex',
      flexDirection: 'column',
      alignItems: 'center',
      boxSizing: 'border-box'
    }}>
      
      {/* Header */}
      <div style={{ width: '100%', maxWidth: '800px', marginBottom: '40px', textAlign: 'center' }}>
        <h1 style={{ color: electricBlue, margin: 0, fontSize: '36px', letterSpacing: '2px', textTransform: 'uppercase', fontWeight: '900' }}>
          electro-demand
        </h1>
      </div>

      <div style={{ width: '100%', maxWidth: '800px', display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
        
        {/* VIEW 1: UPLOAD AREA */}
        {!forecastData && (
          <div style={{ width: '100%', maxWidth: '500px', display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
            
            <label style={{ 
              width: '100%', 
              border: `2px dashed ${electricBlue}`, 
              borderRadius: '12px', 
              padding: '60px 20px', 
              display: 'flex', 
              flexDirection: 'column', 
              alignItems: 'center', 
              cursor: 'pointer',
              backgroundColor: '#e5e7eb', // Greyish white / light grey
              boxSizing: 'border-box'
            }}>
              <input 
                type="file" 
                style={{ display: 'none' }} 
                accept=".csv" 
                onChange={handleFileChange} 
              />
              <span style={{ fontSize: '18px', fontWeight: 'bold', color: '#111827', textAlign: 'center' }}>
                {file ? file.name : "Click or Drag to Upload CSV"}
              </span>
              <span style={{ fontSize: '14px', color: '#4b5563', marginTop: '10px', fontWeight: 'bold' }}>
                {file ? "Ready to predict" : "Historical data format"}
              </span>
            </label>

            {error && (
              <div style={{ marginTop: '20px', color: '#ff4d4d', fontWeight: 'bold' }}>
                {error}
              </div>
            )}

            <button 
              onClick={handleGenerateForecast} 
              disabled={loading || !file}
              style={{
                marginTop: '30px',
                width: '100%',
                backgroundColor: (loading || !file) ? '#333333' : '#e5e7eb',
                color: (loading || !file) ? '#888888' : '#111827',
                border: 'none',
                padding: '16px',
                fontSize: '18px',
                fontWeight: 'bold',
                borderRadius: '8px',
                cursor: (loading || !file) ? 'not-allowed' : 'pointer'
              }}
            >
              {loading ? "Processing Data..." : "Predict Next 6 Hours"}
            </button>

            {/* Sample CSV Data */}
            <div style={{
              marginTop: '50px',
              width: '100%',
              backgroundColor: bgPanel,
              borderRadius: '12px',
              padding: '20px',
              boxSizing: 'border-box',
              border: '1px solid #333333'
            }}>
              <h3 style={{ color: electricBlue, marginTop: 0, marginBottom: '12px', fontSize: '15px', textTransform: 'uppercase', letterSpacing: '1px' }}>
                Sample CSV Structure
              </h3>
              <p style={{ color: '#aaaaaa', fontSize: '13px', marginBottom: '16px', lineHeight: '1.5' }}>
                Your dataset must contain historical timestamps and energy demand values. The backend will automatically detect columns named <strong>timestamp</strong>, <strong>datetime</strong>, <strong>date</strong> and <strong>demand</strong>, <strong>nat_demand</strong>, etc.
              </p>
              <div style={{ overflowX: 'auto', borderRadius: '6px', border: '1px solid #333333' }}>
                <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left', fontSize: '13px' }}>
                  <thead style={{ backgroundColor: '#2a2a2a' }}>
                    <tr>
                      <th style={{ padding: '10px 12px', color: '#dddddd', borderBottom: '1px solid #444444', fontWeight: 'bold' }}>datetime</th>
                      <th style={{ padding: '10px 12px', color: '#dddddd', borderBottom: '1px solid #444444', fontWeight: 'bold' }}>nat_demand</th>
                      <th style={{ padding: '10px 12px', color: '#dddddd', borderBottom: '1px solid #444444', fontWeight: 'bold' }}>temperature</th>
                      <th style={{ padding: '10px 12px', color: '#dddddd', borderBottom: '1px solid #444444', fontWeight: 'bold' }}>humidity</th>
                      <th style={{ padding: '10px 12px', color: '#dddddd', borderBottom: '1px solid #444444', fontWeight: 'bold' }}>wind_speed</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td style={{ padding: '10px 12px', fontFamily: 'monospace', borderBottom: '1px solid #333333', color: '#aaaaaa' }}>2024-03-29 00:00:00</td>
                      <td style={{ padding: '10px 12px', fontFamily: 'monospace', borderBottom: '1px solid #333333', color: electricBlue, fontWeight: 'bold' }}>1140.50</td>
                      <td style={{ padding: '10px 12px', fontFamily: 'monospace', borderBottom: '1px solid #333333', color: '#aaaaaa' }}>22.5</td>
                      <td style={{ padding: '10px 12px', fontFamily: 'monospace', borderBottom: '1px solid #333333', color: '#aaaaaa' }}>65</td>
                      <td style={{ padding: '10px 12px', fontFamily: 'monospace', borderBottom: '1px solid #333333', color: '#aaaaaa' }}>15.2</td>
                    </tr>
                    <tr>
                      <td style={{ padding: '10px 12px', fontFamily: 'monospace', borderBottom: '1px solid #333333', color: '#aaaaaa' }}>2024-03-29 01:00:00</td>
                      <td style={{ padding: '10px 12px', fontFamily: 'monospace', borderBottom: '1px solid #333333', color: electricBlue, fontWeight: 'bold' }}>1080.20</td>
                      <td style={{ padding: '10px 12px', fontFamily: 'monospace', borderBottom: '1px solid #333333', color: '#aaaaaa' }}>21.0</td>
                      <td style={{ padding: '10px 12px', fontFamily: 'monospace', borderBottom: '1px solid #333333', color: '#aaaaaa' }}>70</td>
                      <td style={{ padding: '10px 12px', fontFamily: 'monospace', borderBottom: '1px solid #333333', color: '#aaaaaa' }}>12.0</td>
                    </tr>
                    <tr>
                      <td style={{ padding: '10px 12px', fontFamily: 'monospace', borderBottom: '1px solid #333333', color: '#aaaaaa' }}>2024-03-29 02:00:00</td>
                      <td style={{ padding: '10px 12px', fontFamily: 'monospace', borderBottom: '1px solid #333333', color: electricBlue, fontWeight: 'bold' }}>1030.15</td>
                      <td style={{ padding: '10px 12px', fontFamily: 'monospace', borderBottom: '1px solid #333333', color: '#aaaaaa' }}>19.5</td>
                      <td style={{ padding: '10px 12px', fontFamily: 'monospace', borderBottom: '1px solid #333333', color: '#aaaaaa' }}>75</td>
                      <td style={{ padding: '10px 12px', fontFamily: 'monospace', borderBottom: '1px solid #333333', color: '#aaaaaa' }}>10.5</td>
                    </tr>
                    <tr>
                      <td style={{ padding: '10px 12px', fontFamily: 'monospace', color: '#aaaaaa' }}>2024-03-29 03:00:00</td>
                      <td style={{ padding: '10px 12px', fontFamily: 'monospace', color: electricBlue, fontWeight: 'bold' }}>960.80</td>
                      <td style={{ padding: '10px 12px', fontFamily: 'monospace', color: '#aaaaaa' }}>18.0</td>
                      <td style={{ padding: '10px 12px', fontFamily: 'monospace', color: '#aaaaaa' }}>80</td>
                      <td style={{ padding: '10px 12px', fontFamily: 'monospace', color: '#aaaaaa' }}>8.0</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {/* VIEW 2: RESULTS AREA */}
        {forecastData && (
          <div style={{ width: '100%', display: 'flex', flexDirection: 'column' }}>
            
            {/* Chart Area */}
            <div style={{ 
              width: '100%', 
              height: '450px', 
              backgroundColor: bgPanel, 
              borderRadius: '12px', 
              padding: '20px', 
              marginBottom: '30px',
              boxSizing: 'border-box'
            }}>
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={chartData} margin={{ top: 20, right: 30, left: 10, bottom: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#333333" vertical={false} />
                  
                  <XAxis 
                    dataKey="displayTime" 
                    tick={{ fill: '#aaaaaa', fontSize: 12 }}
                    tickMargin={12}
                    axisLine={{ stroke: '#555555' }}
                  />
                  
                  <YAxis 
                    domain={['auto', 'auto']}
                    tick={{ fill: '#aaaaaa', fontSize: 12 }}
                    axisLine={{ stroke: '#555555' }}
                    tickLine={{ stroke: '#555555' }}
                  />
                  
                  <Tooltip 
                    contentStyle={{ backgroundColor: '#222222', border: '1px solid #444444', borderRadius: '8px' }}
                    itemStyle={{ color: '#ffffff' }}
                  />
                  
                  <Legend wrapperStyle={{ paddingTop: '10px' }} />
                  
                  <Line 
                    type="monotone" 
                    dataKey="historical" 
                    name="Historical (Past 48 Hrs)" 
                    stroke="#1f77b4" 
                    strokeWidth={3} 
                    dot={false}
                    activeDot={{ r: 6, fill: '#1f77b4' }}
                    isAnimationActive={false}
                  />
                  
                  <Line 
                    type="monotone" 
                    dataKey="forecast" 
                    name="Forecast (Next 6 Hrs)" 
                    stroke="#ff7f0e" 
                    strokeWidth={3} 
                    dot={{ r: 5, fill: '#ff7f0e', strokeWidth: 0 }}
                    activeDot={{ r: 7 }}
                    isAnimationActive={false}
                  />
                </ComposedChart>
              </ResponsiveContainer>
            </div>

            {/* Data Table */}
            <div style={{ 
              width: '100%', 
              backgroundColor: bgPanel, 
              borderRadius: '12px', 
              overflow: 'hidden', 
              marginBottom: '30px' 
            }}>
              <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left' }}>
                <thead style={{ backgroundColor: '#2a2a2a' }}>
                  <tr>
                    <th style={{ padding: '16px', color: '#aaaaaa', fontSize: '14px', textTransform: 'uppercase' }}>Future Timestamp</th>
                    <th style={{ padding: '16px', color: '#aaaaaa', fontSize: '14px', textTransform: 'uppercase', textAlign: 'right' }}>Predicted Demand (MW)</th>
                  </tr>
                </thead>
                <tbody>
                  {forecastData.map((item, idx) => (
                    <tr key={idx} style={{ borderTop: '1px solid #333333' }}>
                      <td style={{ padding: '16px', fontFamily: 'monospace' }}>{item.timestamp}</td>
                      <td style={{ padding: '16px', fontFamily: 'monospace', textAlign: 'right', color: electricBlue, fontWeight: 'bold' }}>
                        {item.predicted_demand_mw.toFixed(2)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Start Over Button */}
            <button 
              onClick={handleStartOver}
              style={{
                alignSelf: 'center',
                backgroundColor: 'transparent',
                border: `2px solid #444444`,
                color: '#cccccc',
                padding: '12px 30px',
                fontSize: '16px',
                fontWeight: 'bold',
                borderRadius: '8px',
                cursor: 'pointer'
              }}
              onMouseOver={(e) => { e.target.style.borderColor = electricBlue; e.target.style.color = electricBlue; }}
              onMouseOut={(e) => { e.target.style.borderColor = '#444444'; e.target.style.color = '#cccccc'; }}
            >
              Upload New File
            </button>

          </div>
        )}

      </div>

      {/* Footer */}
      <div style={{ 
        marginTop: 'auto', 
        paddingTop: '60px', 
        paddingBottom: '20px',
        color: '#555555', 
        fontSize: '14px', 
        letterSpacing: '2px', 
        textTransform: 'uppercase',
        fontWeight: 'bold'
      }}>
        electro-demand
      </div>

    </div>
  );
}

export default App;
