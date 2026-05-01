# import fitz
# import re 

# def pdf_extract(text):
#     text=re.sub(r'\n\n','',text)
#     return text 

# text="hello\n\n\nworld"
# result=pdf_extract(text)
# print(result)

# import fitz

# #word based chunking :

# def chunk_text(text,chunk_size=100):
#     words=text.split() #it will handles the spaces 
#     chunks=[] #a empty list to store the words

#     for i in range(0,len(words),chunk_size):# it start from zero , count till word length then jump to chunk_size
#         chunk=words[i:i+chunk_size]# it will split word into single words
#         chunk_text="".join(chunk)#it will tackle the white space between (i guess)
#         chunks.append(chunk_text)#it will add the data into chunk_text

#         return chunks# return the output


# # so above is the preprocessing pipeline for prototype