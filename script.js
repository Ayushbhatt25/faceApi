const imageUpload = document.getElementById('imageUpload')

Promise.all([
  faceapi.nets.faceRecognitionNet.loadFromUri('/models'),
  faceapi.nets.faceLandmark68Net.loadFromUri('/models'),
  faceapi.nets.ssdMobilenetv1.loadFromUri('/models')
]).then(start)

async function start() {
  const container = document.createElement('div')
  container.style.position = 'relative'
  container.style.margin = '20px'
  document.body.append(container)
  
  // Create results display area
  const resultsDiv = document.createElement('div')
  resultsDiv.style.marginTop = '20px'
  resultsDiv.style.padding = '10px'
  resultsDiv.style.border = '1px solid #ccc'
  resultsDiv.style.borderRadius = '5px'
  resultsDiv.style.backgroundColor = '#f9f9f9'
  resultsDiv.innerHTML = '<h3>Face Recognition Results:</h3>'
  document.body.append(resultsDiv)
  
  const labeledFaceDescriptors = await loadLabeledImages()
  const faceMatcher = new faceapi.FaceMatcher(labeledFaceDescriptors, 0.6)
  let image
  let canvas
  
  // Update the "Loaded" text
  const loadedText = document.createElement('div')
  loadedText.textContent = 'Models Loaded Successfully!'
  loadedText.style.color = 'green'
  loadedText.style.fontWeight = 'bold'
  loadedText.style.margin = '10px 0'
  document.body.append(loadedText)
  
  imageUpload.addEventListener('change', async () => {
    if (image) image.remove()
    if (canvas) canvas.remove()
    
    // Clear previous results
    resultsDiv.innerHTML = '<h3>Face Recognition Results:</h3>'
    
    try {
      image = await faceapi.bufferToImage(imageUpload.files[0])
      container.append(image)
      canvas = faceapi.createCanvasFromMedia(image)
      canvas.style.border = '2px solid #333'
      container.append(canvas)
      
      const displaySize = { width: image.width, height: image.height }
      faceapi.matchDimensions(canvas, displaySize)
      
      const detections = await faceapi.detectAllFaces(image).withFaceLandmarks().withFaceDescriptors()
      const resizedDetections = faceapi.resizeResults(detections, displaySize)
      const results = resizedDetections.map(d => faceMatcher.findBestMatch(d.descriptor))

      console.log(`Detected ${detections.length} faces`)
      
      // Display results on page
      if (results.length === 0) {
        resultsDiv.innerHTML += '<p>No faces detected in the image.</p>'
      } else {
        resultsDiv.innerHTML += `<p><strong>Detected ${results.length} face(s):</strong></p>`
        
        results.forEach((result, i) => {
          const confidence = (1 - result.distance) * 100
          const displayLabel = confidence < 50 ? 'unknown' : result.label
          
          console.log(`Face ${i + 1}: ${displayLabel} (confidence: ${confidence.toFixed(1)}%)`)
          
          // Add result to page
          const resultItem = document.createElement('div')
          resultItem.style.margin = '5px 0'
          resultItem.style.padding = '5px'
          resultItem.style.backgroundColor = 'white'
          resultItem.style.borderRadius = '3px'
          resultItem.innerHTML = `
            <strong>Face ${i + 1}:</strong> ${displayLabel} 
            <span style="color: #666;">(confidence: ${confidence.toFixed(1)}%)</span>
          `
          resultsDiv.append(resultItem)
          
          // Draw bounding box on canvas
          const box = resizedDetections[i].detection.box
          const drawBox = new faceapi.draw.DrawBox(box, { 
            label: `${displayLabel} (${confidence.toFixed(1)}%)`,
            boxColor: confidence < 50 ? 'orange' : 'red',
            lineWidth: 2
          })
          drawBox.draw(canvas)
        })
      }
    } catch (error) {
      console.error('Error processing image:', error)
      resultsDiv.innerHTML += `<p style="color: red;">Error processing image: ${error.message}</p>`
    }
  })
}

function loadLabeledImages() {
  const labels = ['ankit jha', 'ayush singh', 'abhinav bhatt']
  return Promise.all(
    labels.map(async label => {
      const descriptions = []
      for (let i = 1; i <= 2; i++) {
        // Try .jpg, .png, and .jpeg extensions
        let img
        try {
          img = await faceapi.fetchImage(`/labeled_images/${label}/${i}.jpg`)
        } catch (error) {
          try {
            img = await faceapi.fetchImage(`/labeled_images/${label}/${i}.png`)
          } catch (pngError) {
            try {
              img = await faceapi.fetchImage(`/labeled_images/${label}/${i}.jpeg`)
            } catch (jpegError) {
              console.warn(`Could not load image for ${label}/${i} (tried .jpg, .png, and .jpeg)`)
              continue
            }
          }
        }
        
        const detections = await faceapi.detectSingleFace(img).withFaceLandmarks().withFaceDescriptor()
        descriptions.push(detections.descriptor)
      }

      return new faceapi.LabeledFaceDescriptors(label, descriptions)
    })
  )
}
