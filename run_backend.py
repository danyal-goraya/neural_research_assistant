import uvicorn

if __name__ == "__main__":
    print("Starting Neural Research Assistant Backend...")
    uvicorn.run("api.main:app", host="127.0.0.1", port=8000, reload=True)
