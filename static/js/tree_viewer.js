document.addEventListener('DOMContentLoaded', function() {
    const treeContainer = document.getElementById('treeContainer');
    const svgElement = treeContainer.querySelector('svg');
    const imgElement = treeContainer.querySelector('img');
    const downloadBtn = document.getElementById('downloadBtn');

    let targetElement = svgElement || imgElement;
    if (!targetElement) {
        console.error('Elemen SVG atau IMG tidak ditemukan.');
        return;
    }

    let initialViewBox = { x: 0, y: 0, width: targetElement.width?.baseVal?.value || targetElement.clientWidth, height: targetElement.height?.baseVal?.value || targetElement.clientHeight };

    let x = initialViewBox.x;
    let y = initialViewBox.y;
    let width = initialViewBox.width;
    let height = initialViewBox.height;

    function updateViewBox() {
        if (targetElement.tagName === 'SVG') {
            targetElement.setAttribute('viewBox', `${x} ${y} ${width} ${height}`);
        } else if (targetElement.tagName === 'IMG') {
            targetElement.style.width = `${width}px`;
            targetElement.style.height = `${height}px`;
            targetElement.style.transform = `translate(${-x}px, ${-y}px)`;
        }
    }

    let isPanning = false;
    let startX, startY;

    treeContainer.addEventListener('mousedown', (e) => {
        if (e.button === 0) {
            isPanning = true;
            startX = e.clientX;
            startY = e.clientY;
            treeContainer.style.cursor = 'grabbing';
        }
    });

    treeContainer.addEventListener('mousemove', (e) => {
        if (!isPanning) return;
        const dx = (e.clientX - startX) * (width / treeContainer.offsetWidth);
        const dy = (e.clientY - startY) * (height / treeContainer.offsetHeight);
        x -= dx;
        y -= dy;
        startX = e.clientX;
        startY = e.clientY;
        updateViewBox();
    });

    treeContainer.addEventListener('mouseup', () => {
        isPanning = false;
        treeContainer.style.cursor = 'grab';
    });

    treeContainer.addEventListener('mouseleave', () => {
        isPanning = false;
        treeContainer.style.cursor = 'grab';
    });

    function zoom(factor, clientX, clientY) {
        const rect = treeContainer.getBoundingClientRect();
        const svgX = clientX - rect.left;
        const svgY = clientY - rect.top;
        const worldX = x + svgX / rect.width * width;
        const worldY = y + svgY / rect.height * height;

        width /= factor;
        height /= factor;

        x = worldX - svgX / rect.width * width;
        y = worldY - svgY / rect.height * height;

        updateViewBox();
    }

    treeContainer.addEventListener('wheel', (e) => {
        e.preventDefault();
        const zoomFactor = e.deltaY < 0 ? 1.1 : 0.9;
        zoom(zoomFactor, e.clientX, e.clientY);
    });

    document.getElementById('zoomInBtn').addEventListener('click', () => {
        const rect = treeContainer.getBoundingClientRect();
        zoom(1.2, rect.left + rect.width / 2, rect.top + rect.height / 2);
    });

    document.getElementById('zoomOutBtn').addEventListener('click', () => {
        const rect = treeContainer.getBoundingClientRect();
        zoom(0.8, rect.left + rect.width / 2, rect.top + rect.height / 2);
    });

    document.getElementById('resetZoomBtn').addEventListener('click', () => {
        x = initialViewBox.x;
        y = initialViewBox.y;
        width = initialViewBox.width;
        height = initialViewBox.height;
        updateViewBox();
    });

    // Download Button Logic
    if (imgElement && downloadBtn) {
        downloadBtn.addEventListener('click', function () {
            const link = document.createElement('a');
            link.href = imgElement.src;
            link.download = 'pohon_keputusan_hd.png';
            link.click();
        });
    }

    treeContainer.style.cursor = 'grab';
});
