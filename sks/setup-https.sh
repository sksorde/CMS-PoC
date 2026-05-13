#!/bin/bash
# ──────────────────────────────────────────────────────────────────
# Quick HTTPS setup for PoC — self-signed cert + Nginx reverse proxy
# Works on: Amazon Linux 2, Amazon Linux 2023, Ubuntu/Debian
# Run once on your g4dn.xlarge EC2 instance
# Usage: chmod +x setup-https.sh && sudo ./setup-https.sh
# ──────────────────────────────────────────────────────────────────

set -e

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'
log()  { echo -e "${GREEN}[✓]${NC} $1"; }
warn() { echo -e "${YELLOW}[!]${NC} $1"; }

# ── 1. Install Nginx (detect package manager) ──
log "Installing Nginx..."

if command -v dnf &> /dev/null; then
    dnf install -y nginx openssl > /dev/null 2>&1
elif command -v yum &> /dev/null; then
    # Amazon Linux 2 may need amazon-linux-extras for nginx
    if command -v amazon-linux-extras &> /dev/null; then
        amazon-linux-extras install -y nginx1 > /dev/null 2>&1 || true
    fi
    yum install -y nginx openssl > /dev/null 2>&1
elif command -v apt-get &> /dev/null; then
    apt-get update -qq
    apt-get install -y -qq nginx openssl > /dev/null 2>&1
else
    echo "ERROR: No supported package manager found (dnf/yum/apt-get)"
    exit 1
fi

log "Nginx installed"

# ── 2. Get EC2 public IP (handles both IMDSv1 and IMDSv2) ──
get_public_ip() {
    # Try IMDSv2 first (token-based)
    TOKEN=$(curl -s -X PUT "http://169.254.169.254/latest/api/token" \
        -H "X-aws-ec2-metadata-token-ttl-seconds: 60" 2>/dev/null) || true
    if [ -n "$TOKEN" ]; then
        curl -s -H "X-aws-ec2-metadata-token: $TOKEN" \
            http://169.254.169.254/latest/meta-data/public-ipv4 2>/dev/null
    else
        # Fall back to IMDSv1
        curl -s http://169.254.169.254/latest/meta-data/public-ipv4 2>/dev/null
    fi
}

PUBLIC_IP=$(get_public_ip)
if [ -z "$PUBLIC_IP" ]; then
    PUBLIC_IP="localhost"
    warn "Could not detect public IP — using 'localhost'"
fi
log "Detected public IP: $PUBLIC_IP"

# ── 3. Generate self-signed certificate (valid 365 days) ──
log "Generating self-signed SSL certificate..."
mkdir -p /etc/nginx/ssl

openssl req -x509 -nodes -days 365 -newkey rsa:2048 \
    -keyout /etc/nginx/ssl/selfsigned.key \
    -out /etc/nginx/ssl/selfsigned.crt \
    -subj "/C=GB/ST=West Yorkshire/L=Leeds/O=DWP/OU=CMS AI Factory/CN=${PUBLIC_IP}" \
    > /dev/null 2>&1

log "Certificate generated"

# ── 4. Configure Nginx as reverse proxy ──
log "Configuring Nginx..."

# Amazon Linux uses /etc/nginx/conf.d/, Ubuntu uses sites-available
NGINX_CONF="/etc/nginx/conf.d/cms-classifier.conf"

cat > "$NGINX_CONF" << 'NGINX'
server {
    listen 80;
    server_name _;
    return 301 https://$host$request_uri;
}

server {
    listen 443 ssl;
    server_name _;

    ssl_certificate     /etc/nginx/ssl/selfsigned.crt;
    ssl_certificate_key /etc/nginx/ssl/selfsigned.key;

    ssl_protocols TLSv1.2 TLSv1.3;
    ssl_ciphers HIGH:!aNULL:!MD5;

    client_max_body_size 10M;

    location / {
        proxy_pass http://127.0.0.1:3001;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 720s;
        proxy_connect_timeout 10s;
    }
}
NGINX

# Remove default config if it conflicts (listens on 80)
if [ -f /etc/nginx/conf.d/default.conf ]; then
    mv /etc/nginx/conf.d/default.conf /etc/nginx/conf.d/default.conf.bak
    log "Moved default.conf out of the way"
fi

# On Ubuntu, also disable the default site
if [ -f /etc/nginx/sites-enabled/default ]; then
    rm -f /etc/nginx/sites-enabled/default
fi

# Test config and start
nginx -t
systemctl restart nginx
systemctl enable nginx

log "Nginx configured and running"

# ── 5. Done ──
echo ""
echo "════════════════════════════════════════════════════"
echo -e "${GREEN}[✓] HTTPS is ready!${NC}"
echo ""
echo "  URL: https://${PUBLIC_IP}"
echo ""
echo "  Your browser will show a certificate warning"
echo "  (expected for self-signed certs in a PoC)."
echo "  Click 'Advanced' → 'Proceed' to continue."
echo ""
echo "  Make sure your EC2 security group allows:"
echo "    - Inbound TCP 443 (HTTPS)"
echo "    - Inbound TCP 80  (redirects to HTTPS)"
echo "    - You can now REMOVE inbound TCP 3001"
echo "════════════════════════════════════════════════════"
