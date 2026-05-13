// static/js/upload.js
class ImageUploader {
    constructor() {
        this.fileInput = document.getElementById('fileInput');
        this.previewContainer = document.getElementById('previewContainer');
        this.imagePreview = document.getElementById('imagePreview');
        this.resultsContainer = document.getElementById('resultsContainer');
        this.loadingIndicator = document.getElementById('loadingIndicator');
        this.errorContainer = document.getElementById('errorContainer');

        this.initializeEventListeners();
    }

    initializeEventListeners() {
        this.fileInput.addEventListener('change', (e) => this.handleFileSelect(e));

        // Add drag and drop support
        const dropZone = document.querySelector('.upload-container');
        dropZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            dropZone.classList.add('border-blue-500');
        });

        dropZone.addEventListener('dragleave', () => {
            dropZone.classList.remove('border-blue-500');
        });

        dropZone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropZone.classList.remove('border-blue-500');
            const fileList = e.dataTransfer.files;
            var selectedFilesList = document.getElementById('file-list');

            for (var i = 0; i < fileList.length; i++) {
                var file = fileList[i];
                if (file) {
                    var listItem = document.createElement('li');
                    listItem.textContent = file.name;
                    selectedFilesList.appendChild(listItem);
                    this.handleFile(file);

                }
            }
        });
    }

    handleFileSelect(e) {
        const fileList = e.target.files;
        var selectedFilesList = document.getElementById('file-list');

        for (var i = 0; i < fileList.length; i++) {
            var file = fileList[i];
            if (file) {
                var listItem = document.createElement('li');
                listItem.textContent = file.name;
                selectedFilesList.appendChild(listItem);
                this.handleFile(file);
            }
        }
    }

    handleFile(file) {
        // Show preview
        const reader = new FileReader();
        let blobData = undefined;
        reader.onload = (e) => {
            blobData = e.target.result;
            // console.log(e.target.result)
            // this.imagePreview.src = e.target.result;
            // this.previewContainer.classList.remove('hidden');
        };
        reader.readAsDataURL(file);

        // Upload and classify
        this.uploadFile(file);
    }

    async uploadFile(file) {
        try {
            this.showLoading(true);
            this.showError('');

            const formData = new FormData();
            formData.append('file', file);

            const response = await fetch('/upload/', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            const resultjson = await response.json();
            console.log(resultjson);
           

            this.displayResults(resultjson, file);

            console.log(resultjson.classifyresults);

            this.resultsContainer.classList.remove('hidden');
        } catch (error) {
            console.error('Error:', error);
            this.showError(`Error uploading image: ${error.message}`);
        } finally {
            this.showLoading(false);
        }
    }

    createPreview(file) {
        const previewItem = document.createElement('div');
        previewItem.className = 'p-2 rounded-lg cursor-pointer';

        const content = document.createElement('div');
        content.className = 'flex flex-col items-center space-x-3';

        const icon = document.createElement('div');

        if (file.type.startsWith('image/')) {
            const img = document.createElement('img');
            img.className = 'object-cover rounded';
            const reader = new FileReader();
            reader.onload = function (e) {
                img.src = e.target.result;
            };
            reader.readAsDataURL(file);
            icon.appendChild(img);
        } else if (file.type === 'application/pdf') {
            icon.innerHTML = `
                <embed
                    src=${URL.createObjectURL(file)}
                    type='application/pdf'
                    class='w-full h-[500px]'
                />
            `;
        }

        const details = document.createElement('div');
        details.innerHTML = `
            <p class="text-sm font-medium text-gray-800 mt-2 truncate">${String(file.name)?.length > 40 ? String(file.name).slice(0, 40) + '...' : file.name}</p>
            <p class="text-xs text-gray-500 mt-1 flex items-center justify-center">${(file.size / 1024).toFixed(1)} KB</p>`;

        content.appendChild(icon);
        content.appendChild(details);
        previewItem.appendChild(content);

        previewItem.addEventListener('click', () => {
            const modal = document.getElementById('modal');
            const modalContent = document.getElementById('modalContent');

            modal.classList.remove('hidden');

            modalContent.innerHTML = '';

            if (file.type.startsWith('image/')) {
                const img = document.createElement('img');
                img.className = 'max-w-full rounded-lg shadow-md';
                img.src = URL.createObjectURL(file);
                modalContent.appendChild(img);
            } else if (file.type === 'application/pdf') {
                modalContent.innerHTML = `
                    <embed
                        src="${URL.createObjectURL(file)}"
                        type="application/pdf"
                        class="w-full h-[70vh] rounded-lg"
                    />
                `;
            } else {
                modalContent.innerHTML = `
                    <div class="text-center p-8">
                        <svg class="w-16 h-16 mx-auto text-gray-400 mb-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"/>
                        </svg>
                        <p class="text-gray-500">Preview not available for this file type</p>
                    </div>
                `;
            }
        });
        return previewItem;
    }

   
    parseKeyInfo(keyInfo) {
        console.log({ 'keyinfor': keyInfo });
        const items = [];
        //const keyValueRegex = /(?:^|,)\s*(?:([^:=]+?)[=:]?\s*([^,]+?)|([^,]+?))\s*(?:,|\$)/g;
        const keyValueRegex = /([A-Za-z ]+):\s*([^,]+)/g;
        let match;

        if (String(keyInfo)?.match(keyValueRegex)) {
            while ((match = keyValueRegex.exec(keyInfo)) !== null) {
                items.push({
                    label: match[1].trim()|| match[3].trim(),
                    value: match[2].trim()|| match[3].trim()
                });
            }
        } else if (typeof keyInfo === 'object' && keyInfo !== null) {
                for (const [key, value] of Object.entries(keyInfo)) {
                    items.push({
                        label: String(key)?.trim(),
                        value: String(value)?.trim()
                    });
                }
            }
        else {
            items.push({
                text: keyInfo
            });
        }
        console.log("ITEMS:"+items);
        return items;
    }

    createCard(pageData) {
        const card = document.createElement('div');
        card.className = 'bg-white rounded-lg shadow-md p-6 w-full mb-4';

        // Page, Category & Confidence
        const metaContainer = document.createElement('div');
        metaContainer.className = 'flex flex-col md:flex-row gap-4 mb-6';

        // Page Number
        const title = document.createElement('h2');
        title.className = 'text-2xl border-2 border-gray-300 font-bold bg-gray-100 uppercase text-gray-700 shadow-md rounded-full w-16 h-16 flex text-center items-center justify-center';
        title.textContent = `${pageData.PageNumber}`;

        // Category
        const categoryDiv = document.createElement('div');
        categoryDiv.className = 'flex-1 rounded bg-blue-100 rounded-full text-center items-center justify-center shadow-md';
        categoryDiv.innerHTML = `
                  <p class="text-md text-blue-600 uppercase font-bold text-center items-center justify-center p-1">Category</p>
                  <p class="text-gray-800 font-medium text-center items-center justify-center">${pageData.Category}</p>
              `;

        // Confidence
        const confidenceDiv = document.createElement('div');
        confidenceDiv.className = 'flex-1 rounded  rounded-full text-center items-center justify-center shadow-md';
        confidenceDiv.style.backgroundColor =
            pageData.Confidence >= 0.9 ? '#d1fae5' :
                pageData.Confidence >= 0.7 ? '#fef3c7' : '#fee2e2';
        confidenceDiv.innerHTML = `
                  <p class="text-md uppercase font-bold p-1 text-center items-center justify-center "
                     style="color: ${pageData.Confidence >= 0.9 ? '#16a34a' :
                pageData.Confidence >= 0.7 ? '#d97706' : '#dc2626'}">
                     Confidence
                  </p>
                  <p class="text-gray-800 font-medium">${(pageData.Confidence * 100).toFixed(0)}%</p>
              `;

        metaContainer.appendChild(title);
        metaContainer.appendChild(categoryDiv);
        metaContainer.appendChild(confidenceDiv);

        // Reasoning
        const reasoning = document.createElement('div');
        reasoning.className = 'mb-6';
        reasoning.innerHTML = `
                  <h3 class="text-lg font-medium mb-2">Reasoning</h3>
                  <p class="text-gray-700">${pageData.Reasoning}</p>
              `;

        // Sentiment
        const sentiment = document.createElement('div');
        sentiment.className = 'mb-6';
        sentiment.innerHTML = `
                  <h3 class="text-lg font-medium mb-2">Sentiment Analysis</h3>
                  <p class="text-gray-700">${pageData.Sentiment}</p>
              `;
        
        // Relevant
        const relevant = document.createElement('div');
        relevant.className = 'mb-6';
        relevant.innerHTML = `
                  <h3 class="text-lg font-medium mb-2">Relevancy</h3>
                  <p class="text-gray-700">${pageData.Relevant}</p>
              `;

        //Key Information
        const keyInfo = document.createElement('div');
        keyInfo.className = 'mb-6';
        const parsedKeyInfo = this.parseKeyInfo(pageData["KeyInformation"]);

        keyInfo.innerHTML = `
                  <h3 class="text-lg font-medium mb-2">Key Information</h3>
                  ${parsedKeyInfo.map(item =>
            item.text ?
                `<p class="text-gray-700">${item.text}</p>` :
                `<div class="flex flex-wrap">
                              <span class="font-bold w-32 md:w-40 text-gray-600">${item.label}:</span>
                              <span class="flex-1">${item.value}</span>
                          </div>`
        ).join('')}
              `;

        // Assemble Card
        card.appendChild(metaContainer);
        card.appendChild(reasoning);
        card.appendChild(sentiment);
        card.appendChild(relevant);
        card.appendChild(keyInfo);
        return card;
    }

    displayResults(resultjson, file) {
        // Display results
        const container = document.getElementById('classificationList');
        console.log(resultjson);

        // Display filename
        const fileNameContainer = document.createElement('div');
        fileNameContainer.className = 'rounded-lg shadow-md p-4 mb-2  text-xl bg-gray-500 uppercase';
        fileNameContainer.innerHTML = `<p class="text-white font-medium text-3xl"><span class="text-white">${resultjson.fileName}</span></p>`;
        container.appendChild(fileNameContainer);

        const mainContainer = document.createElement('div');
        mainContainer.className = 'flex w-full rounded-lg bg-white';

        const previewContainer = document.createElement('div');
        previewContainer.className = 'w-[20%] bg-gray-200 p-4 flex item-center justify-center';

        const preview = this.createPreview(file);
        previewContainer.appendChild(preview);

        const cardContainer = document.createElement('div');
        cardContainer.className = 'w-[80%] bg-gray-100 p-4';

        mainContainer.appendChild(previewContainer);
       
        resultjson.classifyresults.forEach(result => {
            const card = this.createCard(result);
            cardContainer.appendChild(card);
        });

        mainContainer.appendChild(cardContainer);
        container.appendChild(mainContainer);

        this.resultsContainer.classList.remove('hidden');
    }

    showLoading(show) {
        this.loadingIndicator.classList.toggle('hidden', !show);
        this.resultsContainer.classList.toggle('hidden', show);
    }

    showError(message) {
        if (message) {
            this.errorContainer.textContent = message;
            this.errorContainer.classList.remove('hidden');
        } else {
            this.errorContainer.classList.add('hidden');
        }
    }
}

// Initialize uploader when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    new ImageUploader();
    
    // Close preview modal
    document.getElementById('closeModal').addEventListener('click', () => {
        document.getElementById('modal').classList.add('hidden');
    });
});

