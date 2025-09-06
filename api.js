import express from "express";
import cors from "cors";
import path from "path";
import { fileURLToPath } from "url";
import fetch from "node-fetch";
import { createRequire } from "module";

// Create require function for CommonJS modules
const require = createRequire(import.meta.url);

// Mock the browser environment for face-api.js
global.self = global;
global.window = global;
global.document = {
  createElement: () => ({
    getContext: () => ({
      drawImage: () => {},
      getImageData: () => ({ data: new Uint8ClampedArray(4) }),
      putImageData: () => {},
      fillRect: () => {},
      strokeRect: () => {},
      beginPath: () => {},
      moveTo: () => {},
      lineTo: () => {},
      stroke: () => {},
      arc: () => {},
      fill: () => {},
      fillText: () => {},
      measureText: () => ({ width: 0 }),
      save: () => {},
      restore: () => {},
      translate: () => {},
      scale: () => {},
      rotate: () => {},
      setTransform: () => {},
      clearRect: () => {},
      rect: () => {},
      clip: () => {},
      createImageData: () => ({ data: new Uint8ClampedArray(4) }),
      createLinearGradient: () => ({}),
      createRadialGradient: () => ({}),
      createPattern: () => ({}),
      isPointInPath: () => false,
      drawFocusIfNeeded: () => {},
      ellipse: () => {},
      lineCap: 'butt',
      lineDashOffset: 0,
      lineJoin: 'miter',
      lineWidth: 1,
      miterLimit: 10,
      shadowBlur: 0,
      shadowColor: 'rgba(0, 0, 0, 0)',
      shadowOffsetX: 0,
      shadowOffsetY: 0,
      textAlign: 'start',
      textBaseline: 'alphabetic',
      globalAlpha: 1,
      globalCompositeOperation: 'source-over',
      imageSmoothingEnabled: true,
      imageSmoothingQuality: 'low',
      canvas: {}
    }),
    width: 300,
    height: 300,
    toDataURL: () => 'data:image/png;base64,',
    toBlob: () => Promise.resolve(new Blob()),
    addEventListener: () => {},
    removeEventListener: () => {},
    dispatchEvent: () => false
  }),
  addEventListener: () => {},
  removeEventListener: () => {},
  createElementNS: () => ({}),
  getElementById: () => null,
  querySelector: () => null,
  querySelectorAll: () => []
};

// Load face-api.js from the minified file
const faceapi = require('./face-api.min.js');

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// Constants
const MAX_RETRIES = 5;
const RETRY_DELAY = 1000; // 1 second
const FACE_MATCHER_THRESHOLD = 0.5;

const app = express();

// Middleware
app.use(express.json({ limit: "50mb" }));
app.use(express.urlencoded({ extended: true, limit: "50mb" }));
app.use(cors());

// Serve static files from the current directory (this will serve all JS, CSS, etc.)
app.use(express.static(__dirname));

// Serve models directory
app.use("/models", express.static(path.join(__dirname, "models")));

// Serve labeled images directory
app.use("/labeled_images", express.static(path.join(__dirname, "labeled_images")));

// Serve the main HTML file
app.get('/', (req, res) => {
  res.sendFile(path.join(__dirname, 'index.html'));
});

// Helper function to delay execution
const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// Enhanced image loading with retry logic
async function loadImageWithRetry(url, retries = MAX_RETRIES) {
  for (let attempt = 1; attempt <= retries; attempt++) {
    try {
      // Use face-api's built-in fetchImage for browser compatibility
      const image = await faceapi.fetchImage(url);
      return image;
    } catch (error) {
      console.error(
        `Attempt ${attempt}/${retries} failed for URL ${url}:`,
        error.message
      );

      if (attempt === retries) {
        throw new Error(
          `Failed to load image after ${retries} attempts: ${error.message}`
        );
      }

      await delay(RETRY_DELAY * attempt); // Exponential backoff
    }
  }
}

// Validate dataset entry
function validateDatasetEntry(entry) {
  if (!entry || typeof entry !== "object") {
    throw new Error("Invalid dataset entry format");
  }

  if (!entry.id || !entry.imglink) {
    throw new Error("Missing required fields: id or imglink");
  }

  if (!/^https?:\/\/.+/.test(entry.imglink)) {
    throw new Error("Invalid image URL format");
  }

  return true;
}

// Process individual face with improved error handling
async function processSingleFace(data) {
  const { id, imglink } = data;

  try {
    validateDatasetEntry(data);

    console.log(`Processing image for id ${id}`);
    const img = await loadImageWithRetry(imglink);

    const detection = await faceapi
      .detectSingleFace(img)
      .withFaceLandmarks()
      .withFaceDescriptor();

    if (!detection) {
      throw new Error("No face detected in image");
    }

    return new faceapi.LabeledFaceDescriptors(id.toString(), [
      detection.descriptor,
    ]);
  } catch (error) {
    console.error(`Error processing image for id ${id}:`, error.message);
    return null;
  }
}

// Enhanced loadLabeledImages function
async function loadLabeledImages(dataset) {
  console.log(`Processing ${dataset.length} images from dataset`);

  const labeledDescriptors = await Promise.all(dataset.map(processSingleFace));

  const validDescriptors = labeledDescriptors.filter((desc) => desc !== null);
  console.log(
    `Generated ${validDescriptors.length} valid descriptors out of ${dataset.length} images`
  );

  if (validDescriptors.length === 0) {
    throw new Error(
      "No valid face descriptors could be generated from the dataset"
    );
  }

  return validDescriptors;
}

// Initialize face-api models
async function initializeModels() {
  const serverUrl = "http://localhost:4000";

  try {
    await Promise.all([
      faceapi.nets.faceRecognitionNet.loadFromUri(`${serverUrl}/models`),
      faceapi.nets.faceLandmark68Net.loadFromUri(`${serverUrl}/models`),
      faceapi.nets.ssdMobilenetv1.loadFromUri(`${serverUrl}/models`),
    ]);
    console.log("Models loaded successfully");
  } catch (error) {
    throw new Error(`Failed to load face recognition models: ${error.message}`);
  }
}

// Main route handler
app.post("/", async (req, res) => {
  try {
    const { dataset, group_img } = req.body;

    // Input validation
    if (!dataset || !Array.isArray(dataset) || dataset.length === 0) {
      return res.status(400).json({
        error: "Invalid dataset format",
        details: "Dataset must be a non-empty array",
      });
    }

    if (!group_img || typeof group_img !== "string") {
      return res.status(400).json({
        error: "Invalid group_img",
        details: "group_img must be a valid URL string",
      });
    }

    // Initialize models
    await initializeModels();

    // Process individual faces
    const labeledFaceDescriptors = await loadLabeledImages(dataset);

    // Process group image
    const image = await loadImageWithRetry(group_img);
    const detections = await faceapi
      .detectAllFaces(image)
      .withFaceLandmarks()
      .withFaceDescriptors();

    if (detections.length === 0) {
      return res.status(400).json({
        error: "No faces detected in group image",
      });
    }

    console.log(`Detected ${detections.length} faces in group image`);

    // Create face matcher with custom threshold
    const faceMatcher = new faceapi.FaceMatcher(
      labeledFaceDescriptors,
      FACE_MATCHER_THRESHOLD
    );

    // Match faces
    const results = detections.map((d) => {
      const match = faceMatcher.findBestMatch(d.descriptor);
      const confidence = (1 - match.distance) * 100;
      
      // If confidence is less than 60%, return "unknown"
      if (confidence < 60) {
        return {
          label: "unknown",
          distance: match.distance,
          confidence: confidence.toFixed(2) + "%",
        };
      }
      
      return {
        label: match.label,
        distance: match.distance,
        confidence: confidence.toFixed(2) + "%",
      };
    });

    // Return results
    res.json({
      success: true,
      totalFacesDetected: detections.length,
      matches: results,
    });
  } catch (error) {
    console.error("Error in POST handler:", error);
    res.status(500).json({
      error: "Internal server error",
      message: error.message,
      stack: process.env.NODE_ENV === "development" ? error.stack : undefined,
    });
  }
});

// Start server
const PORT = process.env.PORT || 4000;
app.listen(PORT, () => {
  console.log(`Server running on port ${PORT}`);
  console.log(`Models directory: ${path.join(__dirname, "models")}`);
});
