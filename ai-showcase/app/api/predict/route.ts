import { NextRequest, NextResponse } from 'next/server';
import http from 'node:http';

export async function POST(req: NextRequest) {
  try {
    const contentType = req.headers.get('content-type') || '';
    const arrayBuffer = await req.arrayBuffer();
    const bodyBuffer = Buffer.from(arrayBuffer);

    const flaskResponse = await new Promise<{
      statusCode: number;
      body: string;
    }>((resolve, reject) => {
      const request = http.request(
        {
          hostname: '127.0.0.1',
          port: 5000,
          path: '/api/predict',
          method: 'POST',
          headers: {
            'Content-Type': contentType,
            'Content-Length': bodyBuffer.length,
          },
        },
        (res) => {
          let data = '';
          res.setEncoding('utf8');
          res.on('data', (chunk) => {
            data += chunk;
          });
          res.on('end', () => {
            resolve({
              statusCode: res.statusCode || 500,
              body: data,
            });
          });
        }
      );

      request.on('error', (err) => {
        reject(err);
      });

      request.write(bodyBuffer);
      request.end();
    });

    if (!flaskResponse.body) {
      return NextResponse.json(
        {
          status: 'error',
          error: `Flask ne khali response bheja (HTTP ${flaskResponse.statusCode})`,
        },
        { status: 500 }
      );
    }

    const parsed = JSON.parse(flaskResponse.body);
    return NextResponse.json(parsed, { status: flaskResponse.statusCode });
  } catch (err: unknown) {
    const nodeErr = err as { code?: string; message?: string };
    const detail = nodeErr?.code
      ? `${nodeErr.code}: ${nodeErr.message || ''}`
      : nodeErr?.message || 'Unknown error';

    return NextResponse.json(
      { status: 'error', error: detail },
      { status: 500 }
    );
  }
}