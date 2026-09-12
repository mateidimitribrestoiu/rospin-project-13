/**
 * ROSPIN 13 - Backend API Connector
 * This script fetches machine learning metrics from the FastAPI backend
 * and dynamically updates the HTML dashboard.
 */
async function fetchBackendData() {
    try {
        // Fetch data from the local FastAPI server
        const response = await fetch('http://127.0.0.1:8000/api/metrics');
        
        if (response.ok) {
            const data = await response.json();
            console.log("Success! Data received from Python API:", data);
            
            // Inject the general performance scores
            document.getElementById("lstm-scor").innerText = data.lstm_accuracy + "%";
            document.getElementById("rf-scor").innerText = data.rf_accuracy + "%";
            document.getElementById("transf-scor").innerText = data.transformer_f1 + "%";
            
            // Format and inject the large parcel number
            const formatParcels = Math.round(data.train_parcels / 1000) + "k";
            document.getElementById("parcele-scor").innerText = formatParcels;

            // Inject LSTM Hyperparameters
            document.getElementById("lstm-hidden").innerText = data.lstm_hidden;
            document.getElementById("lstm-layers").innerText = data.lstm_layers;
            document.getElementById("lstm-lr").innerText = data.lstm_lr;
            document.getElementById("lstm-batch").innerText = data.lstm_batch;
            
            // Inject Random Forest Hyperparameters
            document.getElementById("rf-estimators").innerText = data.rf_estimators;
            document.getElementById("rf-depth").innerText = data.rf_depth;
            document.getElementById("rf-weight").innerText = data.rf_weight;
            document.getElementById("rf-criterion").innerText = data.rf_criterion;

            // --- CROP DISTRIBUTION CHART ---
            const chartCanvas = document.getElementById('cropDistributionChart');
            if (chartCanvas) {
                new Chart(chartCanvas, {
                    type: 'doughnut',
                    data: {
                        labels: data.crop_distribution.labels,
                        datasets: [{
                            data: data.crop_distribution.data,
                            backgroundColor: data.crop_distribution.colors,
                            borderColor: "#ffffff",
                            borderWidth: 2
                        }]
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        cutout: '75%',
                        plugins: {
                            legend: { display: false }
                        }
                    }
                });

                const legendContainer = document.getElementById('cropDistributionLegend');
                let legendHTML = "";
                data.crop_distribution.labels.forEach((label, index) => {
                    const color = data.crop_distribution.colors[index];
                    legendHTML += `<span class="me-3 fw-bold text-muted"><i class="mdi mdi-circle" style="color: ${color}; font-size: 14px; margin-right: 5px;"></i>${label}</span>`;
                });
                legendContainer.innerHTML = legendHTML;
            }

            // --- EARLY-SEASON EVOLUTION CHART ---
            const lineCanvas = document.getElementById('earlySeasonChart');
            if (lineCanvas) {
                new Chart(lineCanvas, {
                    type: 'bar', 
                    data: {
                        labels: data.early_season.luni,
                        datasets: [{
                            label: 'Model Accuracy (%)',
                            data: data.early_season.acuratete,
                            backgroundColor: '#1F3BB3',
                            borderRadius: 4
                        }]
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        scales: {
                            y: {
                                beginAtZero: true,
                                max: 100 
                            }
                        },
                        plugins: {
                            legend: { display: false }
                        }
                    }
                });

                document.getElementById('earlySeasonLegend').innerHTML = 
                    `<span class="fw-bold text-muted"><i class="mdi mdi-circle text-primary me-1"></i>Accuracy Evolution</span>`;
            }

        } else {
            console.warn("Backend responded, but with an error status.");
        }
    } catch (error) {
        console.error("Could not connect to the Python backend. Ensure the Uvicorn server is running!", error);
    }
}

// Trigger the fetch function as soon as the HTML page is fully loaded
document.addEventListener("DOMContentLoaded", fetchBackendData);
